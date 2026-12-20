"""Statistical core of the audit (pre-registered). All functions are pure numpy/scipy so they can be simulation-tested."""
import numpy as np
from scipy import stats

IOUS = np.linspace(0.5, 0.95, 10)


# ---------- per-image match tables and weighted mAP (for the image level of the hierarchical bootstrap) ----------
def box_iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-12)


def match_image(pred, gt):
    """pred: [n,6] xyxy,conf,cls; gt: [m,5] cls,xyxy. Returns (cls, conf, tp[n,10]) and gt class counts.
    Greedy matching per IoU threshold in descending confidence, within class (COCO / Ultralytics convention)."""
    pred = pred[np.argsort(-pred[:, 4])] if len(pred) else pred.reshape(0, 6)
    tp = np.zeros((len(pred), len(IOUS)), bool)
    if len(pred) and len(gt):
        iou = box_iou(pred[:, :4], gt[:, 1:])
        iou[pred[:, 5][:, None] != gt[:, 0][None]] = 0
        for t, thr in enumerate(IOUS):
            used = np.zeros(len(gt), bool)
            for i in range(len(pred)):
                cand = np.where((iou[i] >= thr) & ~used)[0]
                if len(cand):
                    j = cand[np.argmax(iou[i, cand])]; used[j] = True; tp[i, t] = True
    return pred[:, 5].astype(int), pred[:, 4], tp, gt[:, 0].astype(int)


def ap_101(rec, prec):
    """COCO 101-point interpolated AP from a monotone-decreasing envelope."""
    mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x) if hasattr(np, "trapezoid") else np.trapz(np.interp(x, mrec, mpre), x)


class MatchTable:
    """Concatenated detections of all test images, with an image index, so image-resampling weights apply cheaply."""

    def __init__(self, per_image, nc):
        self.nc = nc
        cls, conf, tp, img, gtc = [], [], [], [], []
        self.n_img = len(per_image)
        self.gt_counts = np.zeros((self.n_img, nc))
        for k, (c, s, t, g) in enumerate(per_image):
            cls.append(c); conf.append(s); tp.append(t); img.append(np.full(len(c), k))
            np.add.at(self.gt_counts[k], g, 1)
        self.cls, self.conf = np.concatenate(cls), np.concatenate(conf)
        self.tp, self.img = np.concatenate(tp), np.concatenate(img)
        o = np.argsort(-self.conf, kind="stable")
        self.cls, self.conf, self.tp, self.img = self.cls[o], self.conf[o], self.tp[o], self.img[o]

    def map(self, w=None):
        """mAP50-95 averaged over classes with ground truth; w = per-image weights (bootstrap counts)."""
        w = np.ones(self.n_img) if w is None else w
        dw, ngt = w[self.img], (self.gt_counts * w[:, None]).sum(0)
        aps = []
        for c in range(self.nc):
            if ngt[c] <= 0:
                continue
            m = self.cls == c
            if not m.any():
                aps.append(0.0); continue
            ww, t = dw[m], self.tp[m]
            ctp, cfp = np.cumsum(ww[:, None] * t, 0), np.cumsum(ww[:, None] * ~t, 0)
            rec, prec = ctp / ngt[c], ctp / np.maximum(ctp + cfp, 1e-12)
            aps.append(np.mean([ap_101(rec[:, j], prec[:, j]) for j in range(len(IOUS))]))
        return float(np.mean(aps)) if aps else 0.0


# ---------- run-level statistics ----------
def seed_sd(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1))


def sd_ci(x, alpha=0.05):
    """Exact chi-square CI for a normal SD."""
    n, s = len(x), seed_sd(x)
    return s * np.sqrt((n - 1) / stats.chi2.ppf(1 - alpha / 2, n - 1)), s * np.sqrt((n - 1) / stats.chi2.ppf(alpha / 2, n - 1))


def power_t(delta, sigma, n, alpha=0.05):
    """Exact power of the two-sided equal-variance two-sample t-test with n seeds per arm (noncentral t)."""
    df, nc = 2 * n - 2, delta / (sigma * np.sqrt(2 / n))
    q = stats.t.ppf(1 - alpha / 2, df)
    pw = stats.nct.sf(q, df, nc) + stats.nct.cdf(-q, df, nc)
    if not np.isfinite(pw):  # scipy's nct can return NaN for large nc; the normal tail is accurate there
        pw = stats.norm.sf(q - nc) + stats.norm.cdf(-q - nc)
    return float(pw)


def mde(sigma, n, alpha=0.05, power=0.8):
    """Smallest true difference detected with the given power using n seeds per arm (exact, noncentral t)."""
    from scipy.optimize import brentq
    return brentq(lambda d: power_t(d, sigma, n, alpha) - power, 1e-9 * sigma, 12 * sigma)


def seeds_needed(sigma, delta, alpha=0.05, power=0.8):
    n = 2
    while power_t(delta, sigma, n, alpha) < power:
        n += 1
    return n


def welch(a, b, alpha=0.05):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b.mean() - a.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = stats.t.ppf(1 - alpha / 2, df)
    return dict(delta=d, lo=d - q * se, hi=d + q * se, p=2 * stats.t.sf(abs(d) / se, df), se=se, df=df)


def tost(a, b, sesoi, alpha=0.05):
    """Equivalence: both one-sided Welch tests against +/- sesoi; returns the larger p (equivalent if < alpha)."""
    w = welch(a, b)
    p_lo = stats.t.sf((w["delta"] + sesoi) / w["se"], w["df"])
    p_hi = stats.t.cdf((w["delta"] - sesoi) / w["se"], w["df"])
    return float(max(p_lo, p_hi))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m); out[o] = np.minimum(adj, 1)
    return out


def expected_max(k):
    """E[max of k iid standard normals] by numerical integration: the expected 'best-of-k seeds' inflation in SD units."""
    from scipy.integrate import quad
    return float(quad(lambda x: x * k * stats.norm.pdf(x) * stats.norm.cdf(x) ** (k - 1), -12, 12)[0])


def boot_weights(rng, n_img, groups=None):
    """Test-image weights for one bootstrap replicate. groups=None: images resampled independently (multinomial counts).
    groups = integer cluster index per image (e.g. the video sequence of each frame): whole clusters are resampled and
    every image inherits its cluster's count, so correlated frames move together (cluster bootstrap)."""
    if groups is None:
        return rng.multinomial(n_img, np.full(n_img, 1 / n_img)).astype(float)
    g = int(groups.max()) + 1
    return rng.multinomial(g, np.full(g, 1 / g)).astype(float)[groups]


def sequence_groups(stems):
    """Cluster index per test image from frame names such as MVI_20035_00011 (sequence = name without frame number)."""
    seqs = np.array([str(s).rsplit("_", 1)[0] for s in stems])
    _, idx = np.unique(seqs, return_inverse=True)
    return idx.astype(np.int64)


def hier_boot_delta(a_runs, b_runs, B=2000, rng=None, image_tables=None):
    """Two-level bootstrap CI for mean(b) - mean(a): resample seeds within arm, then (optionally) test images.
    a_runs/b_runs: arrays of run-level mAP. image_tables: optional (list_a, list_b) of MatchTable per run,
    sharing one image set; the same image weights are used for both arms (a paired image level)."""
    rng = rng or np.random.default_rng(0)
    a_runs, b_runs = np.asarray(a_runs), np.asarray(b_runs)
    out = np.empty(B)
    for i in range(B):
        ia, ib = rng.integers(0, len(a_runs), len(a_runs)), rng.integers(0, len(b_runs), len(b_runs))
        if image_tables is None:
            out[i] = b_runs[ib].mean() - a_runs[ia].mean()
        else:
            ta, tb = image_tables
            w = boot_weights(rng, ta[0].n_img)
            out[i] = np.mean([tb[j].map(w) for j in ib]) - np.mean([ta[j].map(w) for j in ia])
    return float(np.mean(b_runs) - np.mean(a_runs)), np.quantile(out, [0.025, 0.975])


# ---------- fork estimator ----------
def fork_calibrate(fork_sds, true_sd):
    """c = true seed SD / mean fork SD, on the calibration dataset."""
    return float(true_sd / np.mean(fork_sds))


def single_run_ci(delta_hat, sd_a, sd_b, alpha=0.05):
    """CI for a single-run comparison when each arm's seed SD is estimated by forks (normal approximation)."""
    se = np.sqrt(sd_a ** 2 + sd_b ** 2)
    z = stats.norm.ppf(1 - alpha / 2)
    return delta_hat - z * se, delta_hat + z * se
