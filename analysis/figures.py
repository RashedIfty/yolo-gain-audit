"""Figures for the paper, drawn at their printed size (text width 390 pt = 5.42 in) so that no scaling shrinks the text.
Usage: python analysis/figures.py -> paper/figures/fig{2..8}_*.pdf (+ .png previews)"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import stats as S

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper/figures"; FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(ROOT / "results/final/final.json"))
J = {}
for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json")):
    j = json.load(open(p)); J[j["row"]["run_id"]] = j
off = lambda j: 100 * j["test_last"]["map"]
W = 5.42  # text width in inches
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans", "axes.titleweight": "bold", "axes.titlelocation": "left"})
INK, GREY, ACC, NEG, POS = "#222222", "#8c8c8c", "#2b6cb0", "#c0392b", "#1e8449"
NAMES = {"se": "SE", "cbam": "CBAM", "eca": "ECA", "coordatt": "CoordAtt", "simam": "SimAM", "ema": "EMA", "bifpn": "BiFPN", "p2": "P2 head",
         "baseline": "Baseline"}
DSN = {"bdd": "BDD100K", "detrac": "UA-DETRAC"}
LIT = json.load(open(ROOT / "results/lit_audit/papers.json"))
claims = np.array([r["max_claim"] for r in LIT if r.get("max_claim") is not None])


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=130)
    plt.close(fig)


def base(ds):
    return [off(j) for j in J.values() if j["row"]["dataset"] == ds and j["row"]["arm"] == "baseline"
            and j["row"]["block"] in ("noise_floor", "fork_parent") and j["row"]["kind"] == "train"]


# Fig 2: seed distributions (top) and published claims (bottom)
fig = plt.figure(figsize=(W, 4.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.75, wspace=0.3)
for i, ds in enumerate(("bdd", "detrac")):
    a = fig.add_subplot(gs[0, i]); v = np.array(base(ds)); n = R["noise"][ds]
    a.axvspan(-n["mde"]["5"], n["mde"]["5"], color=ACC, alpha=0.1, lw=0)
    a.scatter(v - v.mean(), np.random.default_rng(1).uniform(-0.35, 0.35, len(v)), s=14, color=ACC, alpha=0.85, lw=0)
    a.set_yticks([]); a.spines["left"].set_visible(False); a.set_ylim(-1, 1)
    a.set_xlabel("mAP50-95 − seed mean (points)")
    a.set_title(f"({'ab'[i]}) {DSN[ds]}: {n['n']} seeds, SD {n['sd']:.2f}")
    a.text(0.98, 0.95, f"shaded: MDE, 5 seeds\n(±{n['mde']['5']:.2f})", transform=a.transAxes, ha="right", va="top", fontsize=7, color=ACC)
a = fig.add_subplot(gs[1, :])
a.hist(np.clip(claims, 0, 20), bins=np.arange(0, 20.5, 0.5), color=GREY, lw=0)
for ds, ls in (("bdd", "--"), ("detrac", "-")):
    a.axvline(R["noise"][ds]["mde"]["5"], color=ACC, ls=ls, lw=1.2, label=f"MDE at 5 seeds, {DSN[ds]} ({R['noise'][ds]['mde']['5']:.2f})")
a.axvline(np.median(claims), color=NEG, lw=1.2, label=f"median claim ({np.median(claims):.1f})")
a.set_xlabel("gain claimed in abstract (points; values above 20 shown at 20)"); a.set_ylabel("papers")
a.set_title(f"(c) {len(claims)} published claims"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.58, 1.0))
save(fig, "fig2_noise_vs_claims")

# Fig 3: module effects, one row per dataset, verdict in a right-hand column
order = ["se", "cbam", "eca", "coordatt", "simam", "ema", "bifpn", "p2"]
fig, axes = plt.subplots(2, 1, figsize=(W, 5.6), gridspec_kw={"hspace": 0.55})
for a, ds, lab in zip(axes, ("bdd", "detrac"), "ab"):
    rows = {r["arm"]: r for r in R["modules"][ds]}
    a.axvspan(-0.5, 0.5, color=GREY, alpha=0.15, lw=0); a.axvline(0, color=INK, lw=0.7)
    for y, m in enumerate(order):
        r = rows[m]
        col = NEG if (r["verdict"] == "different" and r["delta"] < 0) else POS if r["verdict"] == "different" else (INK if r["verdict"] == "equivalent" else GREY)
        a.plot(r["ci_hier"], [y, y], color=col, lw=1.2, alpha=0.45, solid_capstyle="butt")
        a.plot(r["ci_seed"], [y, y], color=col, lw=3.2, solid_capstyle="butt")
        a.plot(r["delta"], y, "o", color=col, ms=4.5)
        verdict = "significant, negligible" if r["verdict"] == "different" and r["tost_p"] < 0.05 else r["verdict"]
        a.text(1.02, y, verdict, transform=a.get_yaxis_transform(), va="center", fontsize=7.5, color=col)
    a.set_yticks(range(len(order))); a.set_yticklabels([NAMES[m] for m in order]); a.invert_yaxis()
    a.set_xlabel("Δ mAP50-95 vs. baseline (points)"); a.set_title(f"({lab}) {DSN[ds]}, 5 seeds per module")
save(fig, "fig3_module_effects")

# Fig 4: MDE and seeds needed
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"wspace": 0.38})
ns = np.arange(2, 21)
for ds, ls in (("bdd", "--"), ("detrac", "-")):
    sd = R["noise"][ds]["sd"]
    ax[0].plot(ns, [S.mde(sd, n) for n in ns], ls, color=ACC, label=DSN[ds])
    d = np.linspace(0.1, 5, 100); ax[1].plot(d, [S.seeds_needed(sd, x) for x in d], ls, color=ACC, label=DSN[ds])
ax[0].set_xlabel("seeds per arm"); ax[0].set_ylabel("MDE (points, 80% power)"); ax[0].legend(frameon=False); ax[0].set_title("(a)")
ax[1].set_xlabel("true gain (points)"); ax[1].set_ylabel("seeds per arm needed"); ax[1].set_yscale("log"); ax[1].set_title("(b)")
ax[1].axvline(np.median(claims), color=NEG, lw=1); ax[1].text(np.median(claims) - 0.05, 300, "median\nclaim", fontsize=7, color=NEG, ha="right")
save(fig, "fig4_mde")

# Fig 5: null-gain budget, one row per dataset
lab = {"seeds5": "best of 5 seeds", "epoch": "checkpoint picked on test", "imgsz": "test resolution picked on test",
       "tta": "test-time augmentation if it helps", "metric": "better of mAP50 / mAP50-95"}
fig, axes = plt.subplots(2, 1, figsize=(W, 4.0), gridspec_kw={"hspace": 0.75})
for a, ds, l in zip(axes, ("bdd", "detrac"), "ab"):
    sh = R["nullgain"][ds]["shapley"]; ks = list(lab)
    a.barh([lab[k] for k in ks], [sh[k] for k in ks], color=[NEG if sh[k] < 0 else ACC for k in ks], height=0.6)
    for y, k in enumerate(ks): a.text(max(sh[k], 0) + 0.02, y, f"{(sh[k] if abs(sh[k]) >= 0.005 else 0.0):+.2f}", va="center", fontsize=7.5)
    a.axvline(0, color=INK, lw=0.6); a.invert_yaxis(); a.set_xlim(0, max(sh.values()) * 1.2)
    a.set_xlabel("Shapley contribution to the null 'gain' (points)")
    a.set_title(f"({l}) {DSN[ds]}: all freedoms together {R['nullgain'][ds]['all'][0]:+.2f} points")
save(fig, "fig5_nullgain")

# Fig 6: leakage. (a) each split scored on its own test set; (b) inflation on the frames that both test sets share
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1]))
lk = {k: v for k, v in R["leakage"].items() if isinstance(v, dict)}
x = np.arange(len(lk))
a.bar(x - 0.19, [v["seq"] for v in lk.values()], 0.38, color=GREY, label="sequence split")
a.bar(x + 0.19, [v["frame"] for v in lk.values()], 0.38, color=NEG, label="frame-random split")
for i, v in enumerate(lk.values()):
    a.text(i + 0.19, v["frame"] + 0.5, f"+{v['delta']:.1f}", ha="center", fontsize=8, fontweight="bold")
a.set_xticks(x); a.set_xticklabels([NAMES[k] for k in lk]); a.set_ylabel("UA-DETRAC mAP50-95"); a.set_ylim(50, 92)
a.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.5); a.set_title("(a) own test sets", fontsize=9)
LSF = ROOT / "results/final/leak_sameframes.json"
if LSF.exists():
    ls = json.load(open(LSF)); arms = [k for k in lk if k in ls["estimate"]]
    est = [ls["estimate"][k] for k in arms]; lo = [ls["ci"][k][0] for k in arms]; hi = [ls["ci"][k][1] for k in arms]
    b.bar(np.arange(len(arms)), est, 0.5, color=NEG, yerr=[np.subtract(est, lo), np.subtract(hi, est)], capsize=3, ecolor=INK, error_kw=dict(lw=0.8))
    b.scatter(np.arange(len(arms)), [lk[k]["delta"] for k in arms], marker="_", s=260, color=INK, zorder=3, label="own test sets (a)")
    for i, (e, h) in enumerate(zip(est, hi)): b.text(i, h + 0.6, f"+{e:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    b.set_xticks(np.arange(len(arms))); b.set_xticklabels([NAMES[k] for k in arms]); b.set_ylim(0, 28)
    b.set_ylabel("inflation (points)"); b.legend(frameon=False, loc="upper center", fontsize=7.5)
    b.set_title(f"(b) {ls['n_common_frames']} identical test frames", fontsize=9)
fig.tight_layout()
save(fig, "fig6_leakage")

# Fig 7: fork estimator
fig, ax = plt.subplots(1, 2, figsize=(W, 2.8), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.15]})
for ds, mk in (("bdd", "o"), ("detrac", "s")):
    ks = sorted([k for k in R["forks"] if k.startswith(ds)], key=lambda k: R["forks"][k]["cost"])
    ax[0].plot([R["forks"][k]["cost"] for k in ks], [R["forks"][k]["fork_sd"] for k in ks], mk + "-", color=ACC if ds == "detrac" else INK, label=f"{DSN[ds]}: fork SD")
    ax[0].axhline(R["noise"][ds]["sd"], color=ACC if ds == "detrac" else INK, ls=":", lw=1)
ax[0].set_xlabel("cost per fork (fraction of a run)"); ax[0].set_ylabel("SD (points)"); ax[0].set_ylim(0, 0.78)
ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=7)
ax[0].set_title("(a) fork SD (dotted: seed SD)")
cv = R["fork_coverage"]; order_cov = [f"{d}_{c}" for d in ("bdd", "detrac") for c in ("uncalibrated", "lodo", "in_dataset")]
labels = {"uncalibrated": "none", "lodo": "cross", "in_dataset": "same"}
xs = np.array([0, 1.15, 2.3, 4.0, 5.15, 6.3])
ax[1].bar(xs, [cv[k]["coverage"] for k in order_cov], color=[INK] * 3 + [ACC] * 3, width=0.75)
ax[1].axhline(0.95, color=NEG, lw=0.8, ls="--"); ax[1].text(6.7, 0.96, "95%", fontsize=7, color=NEG, ha="right", va="bottom")
ax[1].set_xticks(xs); ax[1].set_xticklabels([labels[k.split("_", 1)[1]] for k in order_cov], fontsize=7.5, rotation=40, ha="right", rotation_mode="anchor")
ax[1].text(1.15, -0.3, "BDD100K", ha="center", transform=ax[1].get_xaxis_transform(), fontsize=8, fontweight="bold")
ax[1].text(5.15, -0.3, "UA-DETRAC", ha="center", transform=ax[1].get_xaxis_transform(), fontsize=8, fontweight="bold")
ax[1].set_ylim(0, 1.08); ax[1].set_ylabel("coverage of single-run 95% CI"); ax[1].set_title("(b) single-run CI coverage")
save(fig, "fig7_fork")

# Fig 8: slices and per-class SD
fig, ax = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"wspace": 0.3})
sl = R["slices"]; ks = sorted(sl, key=lambda k: -sl[k]["n_images"])
ax[0].bar(range(len(ks)), [sl[k]["sd"] for k in ks], color=ACC); ax[0].set_xticks(range(len(ks)))
ax[0].set_xticklabels([f"{k} ({sl[k]['n_images']})" for k in ks], rotation=45, ha="right", fontsize=7.5)
ax[0].set_ylabel("seed SD of mAP50-95 (points)"); ax[0].set_title("(a) test-set slices (images)")
pc = R["per_class_sd"]; ks2 = sorted(pc, key=lambda k: -pc[k]["sd"])
ax[1].bar(range(len(ks2)), [pc[k]["sd"] for k in ks2], color=GREY); ax[1].set_xticks(range(len(ks2)))
ax[1].set_xticklabels(ks2, rotation=45, ha="right", fontsize=7.5); ax[1].set_ylabel("seed SD of class AP (points)")
ax[1].set_title("(b) per class")
save(fig, "fig8_slices")
print("figures written:", sorted(p.name for p in FIG.glob("fig*.pdf")))
