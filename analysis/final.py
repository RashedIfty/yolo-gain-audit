"""Final (pre-registered) analysis. Point estimates and run-level tests use the official Ultralytics mAP50-95 (done.json);
image-level quantities (hierarchical bootstrap, slices) use the match tables (analysis/image_level.py), whose run-to-run
differences track the official values (offset checked in final/offset.json).
Usage: python analysis/final.py [--B 1000]  -> results/final/*.json and paper/tables/*.tex"""
import argparse, collections, csv, glob, itertools, json, math, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import stats as S
import image_level as L

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final"; OUT.mkdir(parents=True, exist_ok=True)
TEX = ROOT / "paper/tables"; TEX.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
MODS = ["se", "cbam", "eca", "coordatt", "simam", "ema", "bifpn", "p2"]
NAMES = {"se": "SE", "cbam": "CBAM", "eca": "ECA", "coordatt": "CoordAtt", "simam": "SimAM", "ema": "EMA", "bifpn": "BiFPN",
         "p2": "P2 head", "baseline": "Baseline"}
J = {}
for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json")):
    j = json.load(open(p)); J[j["row"]["run_id"]] = j
off = lambda j: 100 * j["test_last"]["map"]
MAIN = ("noise_floor", "modules", "fork_parent")


def runs(ds, arm, blocks=MAIN, kind="train"):
    return sorted((r for r in J.values() if r["row"]["dataset"] == ds and r["row"]["arm"] == arm and r["row"]["block"] in blocks
                   and r["row"]["kind"] == kind), key=lambda r: int(r["row"]["seed"]))


R = {}
# ---------------- RQ1: noise floor, variance sources, MDE ----------------
R["noise"] = {}
for ds in ("bdd", "detrac"):
    v = [off(j) for j in runs(ds, "baseline")]; sd = S.seed_sd(v); lo, hi = S.sd_ci(v)
    R["noise"][ds] = dict(n=len(v), mean=float(np.mean(v)), sd=sd, sd_lo=lo, sd_hi=hi, range=[min(v), max(v)],
                          mde={n: S.mde(sd, n) for n in (2, 3, 5, 10, 20)}, seeds_for={d: S.seeds_needed(sd, d) for d in (0.1, 0.2, 0.5, 1.0)},
                          best_of={k: S.expected_max(k) * sd for k in (1, 3, 5, 10)})
vs = {b: [off(j) for j in runs("bdd", "baseline", (b,))] for b in ("var_init", "var_data", "var_nondet")}
R["var_sources"] = {b: dict(n=len(v), mean=float(np.mean(v)), sd=S.seed_sd(v), sd_ci=S.sd_ci(v) if len(v) > 2 and S.seed_sd(v) > 0 else None)
                    for b, v in vs.items()}

# ---------------- RQ2: module effects (run level + hierarchical seed x image bootstrap) ----------------
rng = np.random.default_rng(20261217)
from concurrent.futures import ProcessPoolExecutor


_T = {}  # loaded once in the parent; forked workers share these arrays copy-on-write (read-only)
_GRP = {"g": None}  # cluster index per test image (UA-DETRAC: video sequence), or None for independent images (BDD100K)


def _replicates(args):
    """B replicates of (module mean - baseline mean) with shared image weights (paired image level) and seeds resampled within arm."""
    seed, nrep, ids = args
    g = np.random.default_rng(seed); n_img = len(next(iter(_T.values())).stems); out = {m: [] for m in ids if m != "baseline"}
    for _ in range(nrep):
        w = S.boot_weights(g, n_img, _GRP["g"]); cache = {}
        mean = lambda arm: np.mean([cache.setdefault(k, _T[k].map(w)) for k in g.choice(ids[arm], len(ids[arm]), replace=True)])
        mb = mean("baseline")
        for m in out:
            out[m].append(100 * (mean(m) - mb))
        if len(out[next(iter(out))]) % 50 == 0:
            print(f"  worker {seed}: {len(out[next(iter(out))])}/{nrep}", flush=True)
    return out


R["modules"] = {}
R["boot_unit"] = {"bdd": "image", "detrac": "sequence"}
for ds in ("bdd", "detrac"):
    base = runs(ds, "baseline"); arms = {m: runs(ds, m) for m in MODS}
    ids = {"baseline": [r["row"]["run_id"] for r in base], **{m: [r["row"]["run_id"] for r in rr] for m, rr in arms.items()}}
    nw = a.workers; per = -(-a.B // nw)
    import multiprocessing as mp
    _T.clear(); _T.update({k: L.Table(L.TAB / f"{k}.npz") for v in ids.values() for k in v})
    _GRP["g"] = S.sequence_groups(next(iter(_T.values())).stems) if ds == "detrac" else None   # frames of one sequence are not independent
    with ProcessPoolExecutor(nw, mp_context=mp.get_context("fork")) as ex:
        parts = list(ex.map(_replicates, [(20261217 + 97 * i + (0 if ds == "bdd" else 5000), per, ids) for i in range(nw)]))
    boot = {m: np.concatenate([p[m] for p in parts])[: a.B] for m in MODS}
    print(ds, "bootstrap done", len(boot[MODS[0]]), flush=True)
    bv = [off(j) for j in base]; rows = []
    for m in MODS:
        x = [off(j) for j in arms[m]]; w = S.welch(bv, x)
        rows.append(dict(arm=m, n=len(x), mean=float(np.mean(x)), delta=w["delta"], ci_seed=[w["lo"], w["hi"]], p=w["p"],
                         ci_hier=list(np.quantile(boot[m], [0.025, 0.975])), tost_p=S.tost(bv, x, 0.5),
                         params=None))
    for r, h in zip(rows, S.holm([r["p"] for r in rows])):
        r["holm_per_dataset"] = float(h)      # sensitivity check: correction within one dataset
    R["modules"][ds] = rows
# pre-specified analysis plan: Holm correction across all 8 modules x 2 datasets (16 tests)
_all = [r for ds in ("bdd", "detrac") for r in R["modules"][ds]]
for r, h in zip(_all, S.holm([r["p"] for r in _all])):
    r["holm"] = float(h); r["verdict"] = "different" if h < 0.05 else ("equivalent" if r["tost_p"] < 0.05 else "inconclusive")

# ---------------- slices (BDD): seed SD of mAP within time-of-day / weather slices ----------------
att = {r["image"]: r for r in csv.DictReader(open(ROOT / "results/gt/data/bdd_sub/attributes.csv")) if r["split"] == "test"}
t0 = L.Table(L.TAB / f"{runs('bdd', 'baseline')[0]['row']['run_id']}.npz")
masks = {"all": np.ones(len(t0.stems))}
for key, vals in (("timeofday", ("daytime", "night", "dawn/dusk")), ("weather", ("clear", "rainy", "snowy", "overcast"))):
    for v in vals:
        mk = np.array([1.0 if att.get(str(s), {}).get(key) == v else 0.0 for s in t0.stems])
        if mk.sum() >= 200: masks[v] = mk
R["slices"] = {}
for name, mk in masks.items():
    v = [100 * L.Table(L.TAB / f"{j['row']['run_id']}.npz").map(mk) for j in runs("bdd", "baseline")]
    R["slices"][name] = dict(n_images=int(mk.sum()), mean=float(np.mean(v)), sd=S.seed_sd(v), mde5=S.mde(S.seed_sd(v), 5))
pc = np.array([j["test_last"]["per_class_map"] for j in runs("bdd", "baseline")]) * 100
names = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
R["per_class_sd"] = {names[c]: dict(mean=float(pc[:, c].mean()), sd=float(pc[:, c].std(ddof=1))) for c in range(pc.shape[1])}

# ---------------- RQ3: null-gain budget (baseline vs baseline), Monte Carlo + Shapley ----------------
R["nullgain"] = {}
for ds in ("bdd", "detrac"):
    ext = [j for j in runs(ds, "baseline", ("noise_floor",)) if j.get("test_tta") is not None]
    allb = runs(ds, "baseline", ("noise_floor",))
    def score(j, opts):
        """Reported mAP50-95 (or mAP50 if 'metric') of one run under a set of protocol freedoms."""
        c = [100 * j["test_last"]["map"]]
        if "epoch" in opts and j.get("test_by_epoch"): c += [100 * v for v in j["test_by_epoch"].values()]
        if "bestval" in opts and j.get("test_best_on_val"): c.append(100 * j["test_best_on_val"]["map"])
        if "imgsz" in opts and j.get("test_imgsz"): c += [100 * v for v in j["test_imgsz"].values()]
        if "tta" in opts and j.get("test_tta") is not None: c.append(100 * j["test_tta"])
        return max(c)
    F = ["seeds5", "epoch", "imgsz", "tta", "metric"]
    def gain(opts, M=4000):
        """Mean reported 'gain' of a null change. 'metric': the researcher reports whichever of mAP50-95 / mAP50 shows the larger gain
        (the extras exist for mAP50-95 only, so the mAP50 path uses best-of-k seeds and last/best checkpoints)."""
        g = []
        for _ in range(M):
            k = 5 if "seeds5" in opts else 1
            prop = rng.choice(len(ext), k, replace=False); basej = allb[rng.integers(len(allb))]
            d = max(score(ext[i], opts) for i in prop) - off(basej)
            if "metric" in opts:
                c50 = lambda j: 100 * max(j["test_last"]["map50"], (j.get("test_best_on_val") or j["test_last"])["map50"])
                d = max(d, max(c50(ext[i]) for i in prop) - 100 * basej["test_last"]["map50"])
            g.append(d)
        return float(np.mean(g)), float(np.quantile(g, 0.5)), float(np.mean(np.array(g) > 0.5))
    vals = {o: gain(set(o)) for r in range(len(F) + 1) for o in itertools.combinations(F, r)}
    shap = {}
    for f in F:
        tot = 0.0
        for r in range(len(F)):
            for o in itertools.combinations([x for x in F if x != f], r):
                wgt = math.factorial(r) * math.factorial(len(F) - r - 1) / math.factorial(len(F))
                tot += wgt * (vals[tuple(sorted(o + (f,), key=F.index))][0] - vals[o][0])
        shap[f] = tot
    R["nullgain"][ds] = dict(n_extras=len(ext), none=vals[()], all=vals[tuple(F)],
                             no_metric=vals[tuple(f for f in F if f != "metric")], shapley=shap,
                             single={f: vals[(f,)] for f in F})

# ---------------- RQ4: leakage ----------------
R["leakage"] = {}
for m in ("baseline", "cbam", "p2"):
    fr = [off(j) for j in runs("detrac_frame", m, ("leakage",))]; sq = [off(j) for j in runs("detrac", m)]
    if fr and sq:
        w = S.welch(sq, fr); R["leakage"][m] = dict(n_frame=len(fr), n_seq=len(sq), frame=float(np.mean(fr)), seq=float(np.mean(sq)),
                                                    delta=w["delta"], ci=[w["lo"], w["hi"]])
for m in ("cbam", "p2"):  # does leakage change the apparent module effect?
    fb, fm = [off(j) for j in runs("detrac_frame", "baseline", ("leakage",))], [off(j) for j in runs("detrac_frame", m, ("leakage",))]
    if len(fb) > 1 and len(fm) > 1:
        R["leakage"][f"{m}_effect_frame"] = S.welch(fb, fm)["delta"]

# ---------------- RQ4: fork estimator (calibration, leave-one-dataset-out coverage) ----------------
fk = collections.defaultdict(list)
for j in J.values():
    r = j["row"]
    if r["kind"] == "fork": fk[(r["dataset"], r["parent"], int(r["fork_epoch"]))].append(off(j))
R["forks"] = {}
for ds in ("bdd", "detrac"):
    true = R["noise"][ds]["sd"]
    for e in sorted({k[2] for k in fk if k[0] == ds}):
        sds = [S.seed_sd(v) for k, v in fk.items() if k[0] == ds and k[2] == e and "baseline" in k[1] and len(v) >= 3]
        if sds: R["forks"][f"{ds}_e{e}"] = dict(parents=len(sds), fork_sd=float(np.mean(sds)), true_sd=true, c=true / float(np.mean(sds)), cost=(11 - e) / 12)
cov = {}
for ds, other in (("bdd", "detrac"), ("detrac", "bdd")):
    key = f"{other}_e8"
    for cname, c in (("uncalibrated", 1.0), ("lodo", R["forks"].get(key, {}).get("c", np.nan)), ("in_dataset", R["forks"].get(f"{ds}_e8", {}).get("c", np.nan))):
        hits = []
        base_par = [k for k in fk if k[0] == ds and k[2] == 8 and "baseline" in k[1]]
        for m in MODS:
            mk = [k for k in fk if k[0] == ds and k[1] == f"{ds}-{m}-s1"]
            if not mk or m not in [x["arm"] for x in R["modules"][ds]]: continue
            true_d = next(x for x in R["modules"][ds] if x["arm"] == m)["delta"]
            sm = c * S.seed_sd(fk[mk[0]]); mpar = off(J[f"{ds}-{m}-s1"])
            for bk in base_par:
                sb = c * S.seed_sd(fk[bk]); d = mpar - off(J[bk[1]])
                lo, hi = S.single_run_ci(d, sm, sb); hits.append(lo <= true_d <= hi)
        cov[f"{ds}_{cname}"] = dict(n=len(hits), coverage=float(np.mean(hits)) if hits else None)
R["fork_coverage"] = cov

json.dump(R, open(OUT / "final.json", "w"), indent=1, default=float)

# ---------------- LaTeX tables ----------------
f2 = lambda x: f"{x:+.2f}"
with open(TEX / "modules.tex", "w") as f:
    for ds, lab in (("bdd", "BDD100K"), ("detrac", "UA-DETRAC")):
        f.write(f"\\multicolumn{{7}}{{l}}{{{lab} (baseline {R['noise'][ds]['mean']:.2f}, $n={R['noise'][ds]['n']}$)}}\\\\\n")
        for r in R["modules"][ds]:
            f.write(f"{NAMES[r['arm']]} & {r['n']} & {f2(r['delta'])} & [{f2(r['ci_seed'][0])}, {f2(r['ci_seed'][1])}] & "
                    f"[{f2(r['ci_hier'][0])}, {f2(r['ci_hier'][1])}] & {('$<$0.001' if r['holm'] < 0.001 else format(r['holm'], '.3f'))} & {r['verdict']}\\\\\n")
with open(TEX / "noise.tex", "w") as f:
    for ds, lab in (("bdd", "BDD100K"), ("detrac", "UA-DETRAC")):
        n = R["noise"][ds]
        f.write(f"{lab} & {n['n']} & {n['mean']:.2f} & {n['sd']:.3f} [{n['sd_lo']:.3f}, {n['sd_hi']:.3f}] & {n['mde'][5]:.2f} & {n['mde'][10]:.2f} & "
                f"{n['seeds_for'][0.5]} & +{n['best_of'][5]:.2f}\\\\\n")
print(json.dumps({k: R[k] for k in ("noise", "var_sources", "leakage", "forks", "fork_coverage")}, indent=1, default=float)[:3500])
for ds in ("bdd", "detrac"):
    for r in R["modules"][ds]:
        print(ds, r["arm"], f"Δ={r['delta']:+.2f} seedCI[{r['ci_seed'][0]:+.2f},{r['ci_seed'][1]:+.2f}] hierCI[{r['ci_hier'][0]:+.2f},{r['ci_hier'][1]:+.2f}] holm={r['holm']:.3f} {r['verdict']}")
print("slices", {k: (v["n_images"], round(v["mean"], 2), round(v["sd"], 3)) for k, v in R["slices"].items()})
print("nullgain", {ds: dict(none=round(v["none"][0], 2), all=round(v["all"][0], 2), no_metric=round(v["no_metric"][0], 2),
                            shapley={k: round(x, 2) for k, x in v["shapley"].items()}) for ds, v in R["nullgain"].items()})
