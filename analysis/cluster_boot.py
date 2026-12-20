"""Sequence-level (cluster) hierarchical bootstrap for the UA-DETRAC module comparisons.

Frames of one UA-DETRAC video sequence are strongly correlated, so the test-image level of the hierarchical bootstrap
resamples whole sequences (every frame inherits its sequence's count); seeds are resampled within each arm as before.
This recomputes only the UA-DETRAC intervals, which is far cheaper than rerunning analysis/final.py (which now applies
the same sequence-level resampling itself).

  python analysis/cluster_boot.py run [--B 2000] [--workers 4]   # needs match tables -> results/final/boot_detrac_sequence.json
  python analysis/cluster_boot.py merge                          # writes the intervals into final.json and paper/tables/modules.tex
"""
import argparse, glob, json, multiprocessing as mp, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import stats as S

MODS = ["se", "cbam", "eca", "coordatt", "simam", "ema", "bifpn", "p2"]
NAMES = {"se": "SE", "cbam": "CBAM", "eca": "ECA", "coordatt": "CoordAtt", "simam": "SimAM", "ema": "EMA", "bifpn": "BiFPN", "p2": "P2 head"}
MAIN = ("noise_floor", "modules", "fork_parent")          # same run selection as analysis/final.py
OUT = ROOT / "results/final/boot_detrac_sequence.json"
_T, _G = {}, {}


def arm_ids(ds="detrac"):
    J = [json.load(open(p))["row"] for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))]
    pick = lambda arm: [r["run_id"] for r in sorted((r for r in J if r["dataset"] == ds and r["arm"] == arm and r["block"] in MAIN
                                                      and r["kind"] == "train"), key=lambda r: int(r["seed"]))]
    return {"baseline": pick("baseline"), **{m: pick(m) for m in MODS}}


def _replicates(args):
    seed, nrep, ids = args
    g = np.random.default_rng(seed); n_img = len(next(iter(_T.values())).stems); out = {m: [] for m in MODS}
    for k in range(nrep):
        w = S.boot_weights(g, n_img, _G["g"]); cache = {}
        mean = lambda arm: np.mean([cache.setdefault(r, _T[r].map(w)) for r in g.choice(ids[arm], len(ids[arm]), replace=True)])
        mb = mean("baseline")
        for m in MODS:
            out[m].append(100 * (mean(m) - mb))
        if (k + 1) % 50 == 0:
            print(f"  worker {seed}: {k + 1}/{nrep}", flush=True)
    return out


def run(B, workers):
    import image_level as L
    ids = arm_ids()
    _T.update({r: L.Table(L.TAB / f"{r}.npz") for v in ids.values() for r in v})
    stems = next(iter(_T.values())).stems
    assert all((t.stems == stems).all() for t in _T.values()), "all tables must share one test-image order"
    _G["g"] = S.sequence_groups(stems)
    per = -(-B // workers)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        parts = list(ex.map(_replicates, [(20261221 + 97 * i, per, ids) for i in range(workers)]))
    boot = {m: np.concatenate([p[m] for p in parts])[:B] for m in MODS}
    res = dict(B=B, unit="sequence", n_sequences=int(_G["g"].max() + 1), n_images=int(len(stems)),
               n_runs={a: len(v) for a, v in ids.items()},
               ci={m: [float(x) for x in np.quantile(boot[m], [0.025, 0.975])] for m in MODS},
               mean={m: float(np.mean(boot[m])) for m in MODS})
    OUT.parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


def merge():
    F = ROOT / "results/final/final.json"; R = json.load(open(F)); b = json.load(open(OUT))
    for r in R["modules"]["detrac"]:
        r.setdefault("ci_hier_image", r["ci_hier"]); r["ci_hier"] = b["ci"][r["arm"]]
    R["boot_unit"] = {"bdd": "image", "detrac": "sequence"}
    R["boot_detrac"] = {k: b[k] for k in ("B", "n_sequences", "n_images")}
    json.dump(R, open(F, "w"), indent=1, default=float)
    f2 = lambda x: f"{x:+.2f}"
    with open(ROOT / "paper/tables/modules.tex", "w") as f:      # same format as analysis/final.py
        for ds, lab in (("bdd", "BDD100K"), ("detrac", "UA-DETRAC")):
            f.write(f"\\multicolumn{{7}}{{l}}{{\\emph{{{lab}}} (baseline {R['noise'][ds]['mean']:.2f}, $n={R['noise'][ds]['n']}$)}}\\\\\n")
            for r in R["modules"][ds]:
                f.write(f"{NAMES[r['arm']]} & {r['n']} & {f2(r['delta'])} & [{f2(r['ci_seed'][0])}, {f2(r['ci_seed'][1])}] & "
                        f"[{f2(r['ci_hier'][0])}, {f2(r['ci_hier'][1])}] & {('$<$0.001' if r['holm'] < 0.001 else format(r['holm'], '.3f'))} & {r['verdict']}\\\\\n")
    for r in R["modules"]["detrac"]:
        print(f"{r['arm']:9s} seed {r['ci_seed']}  image {[round(x, 2) for x in r['ci_hier_image']]}  sequence {[round(x, 2) for x in r['ci_hier']]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "merge"])
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.B, a.workers) if a.cmd == "run" else merge()
