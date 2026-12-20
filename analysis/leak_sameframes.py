"""Frame-split leakage measured on identical test frames.

The frame-random and the sequence-level UA-DETRAC splits have different test sets, so comparing their scores mixes
leakage with test-set composition. A subset of frames lies in both test sets. On those frames the frame-split models are
leaky (neighbouring frames of the same sequence were in their training data) and the sequence-split models are clean
(the whole sequence was held out), so the difference isolates leakage. Uncertainty: seeds resampled within each arm and
split, and the common frames resampled by sequence (cluster bootstrap), with the same sequence counts for both splits.

  python analysis/leak_sameframes.py [--B 2000] [--workers 4]   # needs match tables -> results/final/leak_sameframes.json
"""
import argparse, glob, json, multiprocessing as mp, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import stats as S
import image_level as L

ARMS = ["baseline", "cbam", "p2"]
OUT = ROOT / "results/final/leak_sameframes.json"
_T, _W = {}, {}


def ids():
    J = [json.load(open(p))["row"] for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))]
    pick = lambda ds, arm, blocks: [r["run_id"] for r in sorted((r for r in J if r["dataset"] == ds and r["arm"] == arm and r["block"] in blocks
                                                                  and r["kind"] == "train"), key=lambda r: int(r["seed"]))]
    return {("seq", a): pick("detrac", a, ("noise_floor", "modules", "fork_parent")) for a in ARMS} | \
           {("frame", a): pick("detrac_frame", a, ("leakage",)) for a in ARMS}


CLASSES = ["car", "bus", "van", "others"]
EXCL = 3   # sensitivity analysis: the rare class 'others' (few boxes, few sequences) left out of the class average


def _scores(table, w):
    """[mAP, mAP without 'others', AP per class] in points; a class without ground truth under w is NaN and skipped."""
    m, aps = table.map(w, return_per_class=True)
    aps = np.asarray(aps, float)
    return np.r_[100 * m, 100 * np.nanmean(np.delete(aps, EXCL)), 100 * aps]


def _point(w_seq, w_frame, I, g):
    """Mean scores per (split, arm) under the given frame weights; seeds resampled if g is given."""
    out = {}
    for (split, arm), runs in I.items():
        sel = runs if g is None else g.choice(runs, len(runs), replace=True)
        w = w_seq if split == "seq" else w_frame
        out[(split, arm)] = np.nanmean([_scores(_T[r], w) for r in sel], axis=0)
    return out


def _summ(m):
    d = {}
    for j, suf in enumerate(["", "_no_others"] + [f"_class_{c}" for c in CLASSES]):
        x = {k: float(v[j]) for k, v in m.items()}
        d |= {f"{a}{suf}": x[("frame", a)] - x[("seq", a)] for a in ARMS}                       # leakage inflation per arm
        if j < 2:
            d |= {f"{a}_effect_seq{suf}": x[("seq", a)] - x[("seq", "baseline")] for a in ARMS[1:]}
            d |= {f"{a}_effect_frame{suf}": x[("frame", a)] - x[("frame", "baseline")] for a in ARMS[1:]}
            d |= {f"{a}_effect_shift{suf}": d[f"{a}_effect_frame{suf}"] - d[f"{a}_effect_seq{suf}"] for a in ARMS[1:]}
    return d


def _replicates(args):
    seed, nrep, I = args
    g = np.random.default_rng(seed); G = _W["groups"].max() + 1; out = []
    for k in range(nrep):
        c = g.multinomial(G, np.full(G, 1 / G)).astype(float)
        out.append(_summ(_point(_W["seq_mask"] * c[_W["seq_grp"]], _W["frame_mask"] * c[_W["frame_grp"]], I, g)))
        if (k + 1) % 50 == 0:
            print(f"  worker {seed}: {k + 1}/{nrep}", flush=True)
    return out


def main(B, workers):
    I = ids()
    _T.update({r: L.Table(L.TAB / f"{r}.npz") for v in I.values() for r in v})
    st_seq, st_frame = _T[I[("seq", "baseline")][0]].stems, _T[I[("frame", "baseline")][0]].stems
    assert all((_T[r].stems == st_seq).all() for a in ARMS for r in I[("seq", a)])
    assert all((_T[r].stems == st_frame).all() for a in ARMS for r in I[("frame", a)])
    common = np.intersect1d(st_seq, st_frame)
    seqs = np.unique([str(s).rsplit("_", 1)[0] for s in common]); pos = {q: i for i, q in enumerate(seqs)}
    grp = lambda stems: np.array([pos.get(str(s).rsplit("_", 1)[0], 0) for s in stems])
    _W.update(seq_mask=np.isin(st_seq, common).astype(float), frame_mask=np.isin(st_frame, common).astype(float),
              seq_grp=grp(st_seq), frame_grp=grp(st_frame), groups=np.arange(len(seqs)))
    est = _summ(_point(_W["seq_mask"], _W["frame_mask"], I, None))
    per = -(-B // workers)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        parts = [x for p in ex.map(_replicates, [(20261222 + 97 * i, per, I) for i in range(workers)]) for x in p][:B]
    ci = {k: [float(q) for q in np.nanquantile([r[k] for r in parts], [0.025, 0.975])] for k in est}
    res = dict(B=B, n_common_frames=int(len(common)), n_sequences=int(len(seqs)),
               n_runs={f"{s}_{a}": len(v) for (s, a), v in I.items()}, estimate=est, ci=ci)
    OUT.parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); main(a.B, a.workers)
