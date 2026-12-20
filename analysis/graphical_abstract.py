"""Graphical abstract (Elsevier: >= 1328 x 531 px, readable at ~13 x 5 cm). Usage: python analysis/graphical_abstract.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results/final/final.json"))
lit = json.load(open(ROOT / "results/lit_audit/papers.json"))
claims = np.array([r["max_claim"] for r in lit if r.get("max_claim") is not None])
INK, GREY, ACC, NEG = "#222222", "#9a9a9a", "#2b6cb0", "#c0392b"
plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 3, figsize=(13 / 2.54, 5.2 / 2.54), gridspec_kw={"wspace": 0.85, "width_ratios": [1, 1, 1.3]})  # drawn at the 13 x 5.2 cm print size
fig.suptitle("A Multi-Seed Statistical Audit of YOLO Modules for Autonomous Vehicle Perception", fontsize=8, fontweight="bold", y=0.985)

# 1 noise floor vs claims
a = ax[0]
bars = [("median claim\n(483 papers)", float(np.median(claims)), GREY),
        ("MDE, 5 seeds\nUA-DETRAC", R["noise"]["detrac"]["mde"]["5"], ACC),
        ("MDE, 5 seeds\nBDD100K", R["noise"]["bdd"]["mde"]["5"], ACC)]
a.barh([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars])
for i, b in enumerate(bars): a.text(b[1] + 0.1, i, f"{b[1]:.2f}", va="center", fontsize=6.5)
a.invert_yaxis(); a.set_xlabel("mAP50-95 points"); a.set_title("Claims vs. noise", loc="center", fontweight="bold", fontsize=7)

# 2 module effects (BDD100K)
a = ax[1]
rows = sorted(R["modules"]["bdd"], key=lambda r: r["delta"])
names = {"se": "SE", "cbam": "CBAM", "eca": "ECA", "coordatt": "CoordAtt", "simam": "SimAM", "ema": "EMA", "bifpn": "BiFPN", "p2": "P2 head"}
a.axvspan(-0.5, 0.5, color=GREY, alpha=0.2, lw=0); a.axvline(0, color=INK, lw=0.8)
for y, r in enumerate(rows):
    c = NEG if r["delta"] < -0.5 else INK
    a.plot(r["ci_seed"], [y, y], color=c, lw=1.6); a.plot(r["delta"], y, "o", color=c, ms=2.5)
a.set_yticks(range(len(rows))); a.set_yticklabels([names[r["arm"]] for r in rows])
a.set_xlabel("Δ vs. baseline (points)"); a.set_title("8 modules (BDD100K)", loc="center", fontweight="bold", fontsize=7)

# 3 gains without any real change
a = ax[2]
g = [("BDD\nfreed.", R["nullgain"]["bdd"]["all"][0], ACC), ("DETRAC\nfreed.", R["nullgain"]["detrac"]["all"][0], ACC),
     ("DETRAC\nleak", R["leakage"]["baseline"]["delta"], NEG)]
a.bar(range(3), [x[1] for x in g], color=[x[2] for x in g])
for i, x in enumerate(g): a.text(i, x[1] + 0.4, f"+{x[1]:.1f}", ha="center", fontsize=6.5, fontweight="bold")
a.set_xticks(range(3)); a.set_xticklabels([x[0] for x in g], fontsize=5); a.set_ylabel("apparent gain (points)"); a.set_ylim(0, 19)
a.set_title("Gains from nothing", loc="center", fontweight="bold", fontsize=7)
fig.subplots_adjust(left=0.135, right=0.985, bottom=0.26, top=0.78)
fig.text(0.5, 0.01, "MDE = minimum detectable effect; grey band = ±0.5 equivalence margin; freed. = protocol freedoms (best-of-5 seeds,\ntest resolution, metric switch); leak = frame-random instead of sequence split of video frames", ha="center", fontsize=4.6, color="#555555")
for ext, kw in (("pdf", {}), ("png", {"dpi": 400})):
    fig.savefig(ROOT / f"paper/graphical_abstract.{ext}", **kw)  # no tight bbox: keeps the 13 x 5.2 cm (2.5:1) canvas
print("written paper/graphical_abstract.pdf/.png")
