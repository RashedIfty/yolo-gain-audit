"""Apply the Holm correction pre-specified in the analysis plan (across all 8 modules x 2 datasets, 16 tests) to the stored
module comparisons, keep the per-dataset correction as a sensitivity check, and rewrite the module table.
Equivalent to what analysis/final.py now computes, without rerunning the bootstrap.  Usage: python analysis/holm_plan.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis"))
import stats as S
from cluster_boot import NAMES

F = ROOT / "results/final/final.json"; R = json.load(open(F))
for ds in ("bdd", "detrac"):
    for r, h in zip(R["modules"][ds], S.holm([r["p"] for r in R["modules"][ds]])):
        r["holm_per_dataset"] = float(h)
rows = [r for ds in ("bdd", "detrac") for r in R["modules"][ds]]
for r, h in zip(rows, S.holm([r["p"] for r in rows])):
    r["holm"] = float(h); r["verdict"] = "different" if h < 0.05 else ("equivalent" if r["tost_p"] < 0.05 else "inconclusive")
R["holm_family"] = "all 16 module comparisons (8 modules x 2 datasets), as pre-specified"
json.dump(R, open(F, "w"), indent=1, default=float)
f2 = lambda x: f"{x:+.2f}"; fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
with open(ROOT / "paper/tables/modules.tex", "w") as f:
    for ds, lab in (("bdd", "BDD100K"), ("detrac", "UA-DETRAC")):
        f.write(f"\\multicolumn{{7}}{{l}}{{{lab} (baseline {R['noise'][ds]['mean']:.2f}, $n={R['noise'][ds]['n']}$)}}\\\\\n")
        for r in R["modules"][ds]:
            f.write(f"{NAMES[r['arm']]} & {r['n']} & {f2(r['delta'])} & [{f2(r['ci_seed'][0])}, {f2(r['ci_seed'][1])}] & "
                    f"[{f2(r['ci_hier'][0])}, {f2(r['ci_hier'][1])}] & {fp(r['holm'])} & {r['verdict']}\\\\\n")
for ds in ("bdd", "detrac"):
    for r in R["modules"][ds]:
        print(f"{ds:7s}{r['arm']:9s} raw {r['p']:.4f}  Holm/16 {r['holm']:.3f}  Holm/8 {r['holm_per_dataset']:.3f}  {r['verdict']}")
