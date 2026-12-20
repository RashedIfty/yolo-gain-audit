"""Simulation checks: each estimator must recover a known truth before it is applied to real runs.
Exits non-zero on failure. Usage: python analysis/sim_check.py"""
import sys
import numpy as np
from scipy import stats
sys.path.insert(0, __import__("os").path.dirname(__file__))
import stats as S

rng = np.random.default_rng(2026)
fails = []
check = lambda ok, msg: (print(("PASS " if ok else "FAIL ") + msg), ok or fails.append(msg))

# 1) Welch CI coverage at n = 5 seeds and Holm/TOST error rates
sig, R = 0.4, 4000
cov = np.mean([(lambda w: w["lo"] <= 0.3 <= w["hi"])(S.welch(rng.normal(30, sig, 5), rng.normal(30.3, sig, 5))) for _ in range(R)])
check(abs(cov - 0.95) < 0.015, f"Welch 95% CI coverage n=5: {cov:.3f}")
t1 = np.mean([S.tost(rng.normal(0, sig, 5), rng.normal(0.5, sig, 5), 0.5) < 0.05 for _ in range(R)])
check(t1 <= 0.055, f"TOST type-I error at the equivalence bound: {t1:.3f}")
fwer = np.mean([(S.holm([S.welch(rng.normal(0, sig, 5), rng.normal(0, sig, 5))["p"] for _ in range(8)]) < 0.05).any()
                for _ in range(1000)])
check(fwer <= 0.06, f"Holm family-wise error over 8 null modules: {fwer:.3f}")

# 2) MDE gives the nominal power
n, d = 5, S.mde(sig, 5)
pw = np.mean([stats.ttest_ind(rng.normal(0, sig, n), rng.normal(d, sig, n)).pvalue < 0.05 for _ in range(R)])
check(abs(pw - 0.8) < 0.02, f"power at the exact MDE (n=5): {pw:.3f}")

# 3) Blom best-of-k inflation
for k in (3, 5, 10):
    sim = rng.normal(size=(200000, k)).max(1).mean()
    check(abs(S.expected_max(k) - sim) < 0.01, f"E[max of {k}] {S.expected_max(k):.3f} vs simulated {sim:.3f}")

# 4) SD CI coverage
c = np.mean([(lambda lo, hi: lo <= sig <= hi)(*S.sd_ci(rng.normal(0, sig, 20))) for _ in range(R)])
check(abs(c - 0.95) < 0.015, f"chi-square SD CI coverage n=20: {c:.3f}")

# 5) weighted mAP equals Ultralytics' AP on the same match tables, and image weights act as replication
try:
    from ultralytics.utils.metrics import ap_per_class
    imgs = []
    for _ in range(60):
        g = rng.integers(0, 3, rng.integers(1, 6))
        gt = np.c_[g, rng.uniform(0, 0.5, (len(g), 2)) @ np.eye(2)]
        gt = np.c_[gt, gt[:, 1:3] + rng.uniform(0.05, 0.3, (len(g), 2))]
        jit = gt[:, 1:] + rng.normal(0, 0.01, (len(g), 4))
        fp = rng.uniform(0, 0.7, (3, 2)); fp = np.c_[fp, fp + 0.1]
        pred = np.r_[np.c_[jit, rng.uniform(0.3, 1, len(g)), gt[:, 0]], np.c_[fp, rng.uniform(0, 0.6, 3), rng.integers(0, 3, 3)]]
        imgs.append(S.match_image(pred, gt))
    T = S.MatchTable(imgs, 3)
    ours = T.map()
    tp = np.concatenate([x[2] for x in imgs]); conf = np.concatenate([x[1] for x in imgs])
    pc = np.concatenate([x[0] for x in imgs]); tc = np.concatenate([x[3] for x in imgs])
    ref = ap_per_class(tp, conf, pc, tc)[5].mean()  # Ultralytics' ap array [nc, 10]
    check(abs(ours - ref) < 0.01, f"weighted mAP vs Ultralytics ap_per_class: {ours:.4f} vs {ref:.4f}")
    T2 = S.MatchTable(imgs + imgs, 3)
    check(abs(T.map(np.full(60, 2.0)) - T2.map()) < 1e-9, "image weight 2 == duplicated images")
except ImportError:
    print("SKIP AP check (ultralytics not installed)")

# cluster bootstrap: frames of a video sequence share a sequence effect, so resampling frames independently undercovers
# while resampling whole sequences keeps nominal coverage (20 sequences x 135 frames, as in the UA-DETRAC test split)
rng = np.random.default_rng(7); G, F, sims, Bc = 20, 135, 400, 400
grp = np.repeat(np.arange(G), F); cov = {"image": 0, "sequence": 0}
for _ in range(sims):
    y = (rng.normal(0, 1, G)[grp] + rng.normal(0, 1, G * F))          # true mean 0; sequence effect + frame noise
    for unit, gr in (("image", None), ("sequence", grp)):
        est = []
        for _b in range(Bc):
            w = S.boot_weights(rng, G * F, gr); est.append((w * y).sum() / w.sum())
        lo, hi = np.quantile(est, [0.025, 0.975]); cov[unit] += lo <= 0 <= hi
ci, cs = cov["image"] / sims, cov["sequence"] / sims
check(0.90 <= cs <= 0.98, f"cluster (sequence) bootstrap coverage {cs:.3f} (image-level resampling: {ci:.3f})")
check(ci < 0.80, f"image-level bootstrap undercovers clustered data: {ci:.3f}")
gw = S.boot_weights(np.random.default_rng(1), 6, np.array([0, 0, 1, 1, 2, 2]))
check(gw[0] == gw[1] and gw[2] == gw[3] and gw[4] == gw[5] and gw.sum() == 6, "frames of one sequence share one weight")
check((S.sequence_groups(["MVI_1_00001", "MVI_1_00011", "MVI_2_00001"]) == [0, 0, 1]).all(), "sequence index from frame names")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
