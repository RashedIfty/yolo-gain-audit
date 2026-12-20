"""Post-reset analyses (session P1): YOLOv8n replication, exploratory from-scratch P2 control, exploratory 36-epoch
convergence check. Writes results/final/post_reset.json and paper/figures/fig9_convergence.pdf.
--dryrun substitutes existing 12-epoch runs for the missing ones, only to exercise the code (results are NOT valid).
Usage: python analysis/post_reset.py [--dryrun]"""
import argparse, csv, glob, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import stats as S

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--dryrun", action="store_true"); a = ap.parse_args()
J = {}
for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json")):
    j = json.load(open(p)); j["_dir"] = str(Path(p).parent); J[j["row"]["run_id"]] = j
F = json.load(open(ROOT / "results/final/final.json"))
m = lambda j: 100 * j["test_last"]["map"]


def get(prefix, n):
    """Runs whose id starts with prefix (seed order); in dry-run mode fall back to stand-ins."""
    xs = sorted((j for k, j in J.items() if k.startswith(prefix) and "-f" not in k), key=lambda j: int(j["row"]["seed"]))
    if not xs and a.dryrun:
        stand = {"bdd-cbambb-s": "bdd-cbam-s", "bdd-emabb-s": "bdd-ema-s", "bdd-sbaseline-s": "bdd-baseline-s",
                 "bdd-sema-s": "bdd-ema-s", "bdd-sp2-s": "bdd-p2-s", "bdd-v8baseline-s": "bdd-baseline-s", "detrac-v8baseline-s": "detrac-baseline-s", "bdd-scratch-baseline-s": "bdd-baseline-s",
                 "bdd-scratch-p2-s": "bdd-p2-s", "bdd-conv36-baseline-s": "bdd-baseline-s", "bdd-conv36-ema-s": "bdd-ema-s",
                 "bdd-conv36-p2-s": "bdd-p2-s"}[prefix]
        xs = sorted((j for k, j in J.items() if k.startswith(stand) and "-f" not in k), key=lambda j: int(j["row"]["seed"]))[:n]
    return xs


R = {"dryrun": a.dryrun}
# YOLOv8n replication: does the noise floor carry over to another architecture?
R["replication"] = {}
for ds in ("bdd", "detrac"):
    v = [m(j) for j in get(f"{ds}-v8baseline-s", 10)]
    if len(v) >= 3:
        sd = S.seed_sd(v); lo, hi = S.sd_ci(v)
        R["replication"][ds] = dict(n=len(v), mean=float(np.mean(v)), sd=sd, sd_lo=lo, sd_hi=hi, mde5=S.mde(sd, 5),
                                    ratio_to_yolo11n=sd / F["noise"][ds]["sd"])
# From-scratch control: is the P2 deficit an architecture effect or a pretraining effect?
b, p = [m(j) for j in get("bdd-scratch-baseline-s", 5)], [m(j) for j in get("bdd-scratch-p2-s", 5)]
if len(b) >= 2 and len(p) >= 2:
    w = S.welch(b, p); coco = next(r for r in F["modules"]["bdd"] if r["arm"] == "p2")
    R["scratch"] = dict(n_base=len(b), n_p2=len(p), mean_base=float(np.mean(b)), mean_p2=float(np.mean(p)), delta=w["delta"],
                        lo=w["lo"], hi=w["hi"], p=w["p"], delta_coco=coco["delta"], rel=w["delta"] / float(np.mean(b)),
                        rel_coco=coco["delta"] / F["noise"]["bdd"]["mean"])
# Convergence: do module effects change at 3x the training length?
conv = {arm: get(f"bdd-conv36-{arm}-s", 3) for arm in ("baseline", "ema", "p2")}
if all(len(v) >= 2 for v in conv.values()):
    cb = [m(j) for j in conv["baseline"]]; R["convergence"] = dict(n=len(cb), mean_base36=float(np.mean(cb)),
                                                                  gain_vs12=float(np.mean(cb)) - F["noise"]["bdd"]["mean"])
    for arm in ("ema", "p2"):
        x = [m(j) for j in conv[arm]]; w = S.welch(cb, x); d12 = next(r for r in F["modules"]["bdd"] if r["arm"] == arm)["delta"]
        R["convergence"][arm] = dict(mean36=float(np.mean(x)), delta36=w["delta"], lo=w["lo"], hi=w["hi"], p=w["p"], delta12=d12)
    # figure: validation mAP50-95 per epoch, 12-epoch runs vs 36-epoch runs (seeds 1-3)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(0.7 * 5.42, 2.6)); col = {"baseline": "#222222", "ema": "#1e8449", "p2": "#c0392b"}
    for arm in ("baseline", "ema", "p2"):
        for runs, ls in ((conv[arm], "-"), (get(f"bdd-{arm}-s", 3), ":")):
            for j in runs:
                c = Path(j["_dir"]) / "train_curve.csv"
                if not c.exists(): continue
                rows = list(csv.DictReader(open(c))); key = next(k for k in rows[0] if "mAP50-95" in k)
                ax.plot([int(float(r["epoch"])) for r in rows], [100 * float(r[key]) for r in rows], ls, color=col[arm], lw=0.8, alpha=0.8)
    for arm in col: ax.plot([], [], color=col[arm], label={"baseline": "Baseline", "ema": "EMA", "p2": "P2 head"}[arm])
    ax.plot([], [], ":", color="grey", label="12 epochs"); ax.plot([], [], "-", color="grey", label="36 epochs")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation mAP50-95"); ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.savefig(ROOT / "paper/figures/fig9_convergence.pdf", bbox_inches="tight"); fig.savefig(ROOT / "paper/figures/fig9_convergence.png", dpi=200, bbox_inches="tight")
def vs(base, x):
    w = S.welch(base, x); return dict(n=len(x), delta=w["delta"], lo=w["lo"], hi=w["hi"], p=w["p"], tost=S.tost(base, x, 0.5))


main_base = [m(j) for j in J.values() if j["row"]["dataset"] == "bdd" and j["row"]["arm"] == "baseline"
             and j["row"]["block"] in ("noise_floor", "fork_parent") and j["row"]["kind"] == "train"]
# Placement check: CBAM and EMA after the backbone C3k2 blocks instead of before the detection head
R["placement"] = {}
for arm, neck in (("cbambb", "cbam"), ("emabb", "ema")):
    x = [m(j) for j in get(f"bdd-{arm}-s", 5)]
    if len(x) >= 2:
        R["placement"][neck] = dict(backbone=vs(main_base, x), neck_delta=next(r for r in F["modules"]["bdd"] if r["arm"] == neck)["delta"])
# Scale check: YOLO11s noise floor and EMA / P2 effects
sb = [m(j) for j in get("bdd-sbaseline-s", 5)]
if len(sb) >= 2:
    R["scale"] = dict(n=len(sb), mean=float(np.mean(sb)), sd=S.seed_sd(sb), mde5=S.mde(S.seed_sd(sb), 5))
    for arm, key in (("sema", "ema"), ("sp2", "p2")):
        x = [m(j) for j in get(f"bdd-{arm}-s", 5)]
        if len(x) >= 2: R["scale"][key] = vs(sb, x)
# Power extension: UA-DETRAC with ten seeds per module (seeds 1-5 pre-specified, 6-10 exploratory)
db = [m(j) for j in J.values() if j["row"]["dataset"] == "detrac" and j["row"]["arm"] == "baseline"
      and j["row"]["block"] in ("noise_floor", "fork_parent") and j["row"]["kind"] == "train"]
rows10 = []
for mod in ("se", "cbam", "eca", "coordatt", "simam", "ema", "bifpn", "p2"):
    x = [m(j) for j in J.values() if j["row"]["dataset"] == "detrac" and j["row"]["arm"] == mod and j["row"]["kind"] == "train"
         and j["row"]["block"] in ("modules", "exploratory_power")]
    if len(x) >= 6:
        rows10.append(dict(arm=mod, **vs(db, x)))
if rows10:
    for r, h in zip(rows10, S.holm([r["p"] for r in rows10])):
        r["holm"] = float(h); r["verdict"] = "different" if h < 0.05 else ("equivalent" if r["tost"] < 0.05 else "inconclusive")
    R["power"] = dict(rows=rows10, n_equiv=sum(r["verdict"] == "equivalent" for r in rows10),
                      n_diff=sum(r["verdict"] == "different" for r in rows10), mde10=S.mde(S.seed_sd(db), 10))
out = ROOT / ("results/final/post_reset_dryrun.json" if a.dryrun else "results/final/post_reset.json")
json.dump(R, open(out, "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float)[:1500])
