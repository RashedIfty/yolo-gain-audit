"""Minimum detectable effect (MDE) calculator for seed-replicated detector comparisons.

Given the seed-to-seed SD of your metric (or one of the noise floors measured in the study), it reports, for a two-arm
comparison with n seeds per arm:
  - the significance cutoff: the smallest observed difference that a two-sided t-test calls significant,
  - the MDE: the smallest true difference detected with the requested power (exact, noncentral t),
  - the expected inflation from reporting the best of k seeds,
and, with --delta, the number of seeds per arm needed to detect a given true gain.

Examples
  python tools/mde_calculator.py --dataset bdd100k                 # YOLO11n noise floor on BDD100K (SD 0.106)
  python tools/mde_calculator.py --dataset ua-detrac --delta 0.5   # seeds needed for a 0.5-point gain
  python tools/mde_calculator.py --sd 0.25 --seeds 3 5 10          # your own noise floor
"""
import argparse, sys
from pathlib import Path
import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import stats as S

NOISE = {"bdd100k": 0.106, "ua-detrac": 0.646}   # YOLO11n, mAP50-95 points, 12 epochs (Table 1 of the article)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--sd", type=float, help="seed-to-seed SD of the metric, in the metric's units (e.g. mAP points)")
g.add_argument("--dataset", choices=sorted(NOISE), help="use a noise floor measured in the study")
ap.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 5, 10, 20], help="seeds per arm to tabulate")
ap.add_argument("--delta", type=float, help="true gain to detect: report the seeds per arm it needs")
ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--power", type=float, default=0.8)
a = ap.parse_args()
sd = a.sd if a.sd is not None else NOISE[a.dataset]

print(f"seed SD = {sd:g}; two-sided alpha = {a.alpha:g}; power = {a.power:g}")
print(f"single run per arm: 95% of null differences lie within +/-{1.96 * np.sqrt(2) * sd:.3f}")
print(f"{'seeds/arm':>9}  {'significance cutoff':>19}  {'MDE':>8}  {'best-of-n inflation':>19}")
for n in a.seeds:
    if n < 2:
        continue
    cut = st.t.ppf(1 - a.alpha / 2, 2 * n - 2) * sd * np.sqrt(2 / n)
    print(f"{n:>9}  {cut:>19.3f}  {S.mde(sd, n, a.alpha, a.power):>8.3f}  {S.expected_max(n) * sd:>19.3f}")
if a.delta is not None:
    print(f"seeds per arm to detect a true gain of {a.delta:g}: {S.seeds_needed(sd, a.delta, a.alpha, a.power)}")
