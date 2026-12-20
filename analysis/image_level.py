"""Image-level match tables for every run (cached), so mAP can be recomputed for any image weighting:
the hierarchical seed x image bootstrap, and slices (night, rain, ...).

Matching follows Ultralytics' DetectionValidator.match_predictions (IoU-greedy, within class), so a table's unweighted mAP
reproduces the mAP50-95 recorded in done.json. Usage:
  python analysis/image_level.py build [--cap 300] [--jobs 8]   # writes results/tables/<run_id>.npz
  python analysis/image_level.py check <run_id>                 # table mAP vs done.json
"""
import argparse, glob, gzip, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
_trap = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 fallback

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "results/gt/data"
TAB = ROOT / "results/tables"; TAB.mkdir(parents=True, exist_ok=True)
SIZE = {"bdd": (1280, 720), "detrac": (960, 540), "detrac_frame": (960, 540)}
DIR = {"bdd": "bdd_sub", "detrac": "detrac_seq", "detrac_frame": "detrac_frame"}
NC = {"bdd": 10, "detrac": 4, "detrac_frame": 4}
IOUV = np.linspace(0.5, 0.95, 10)


def load_gt(ds):
    W, H = SIZE[ds]; out = {}
    for p in sorted((GT / DIR[ds] / "labels/test").glob("*.txt")):
        a = np.loadtxt(p, ndmin=2) if p.stat().st_size else np.zeros((0, 5))
        c, x, y, w, h = a.T if len(a) else (np.zeros(0),) * 5
        out[p.stem] = np.c_[c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H].astype(np.float32)
    return out


def iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def match(pc, pb, gc, gb):
    """Ultralytics match_predictions: correct[n_pred, 10]."""
    correct = np.zeros((len(pc), 10), bool)
    if not len(pc) or not len(gc):
        return correct
    io = iou(gb, pb) * (gc[:, None] == pc[None, :])  # [n_gt, n_pred]
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(io >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[io[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def build_one(args):
    run_dir, ds, cap = args[:3]
    tab = Path(args[3]) if len(args) > 3 else TAB
    tab.mkdir(parents=True, exist_ok=True)
    rid = Path(run_dir).name
    out = tab / f"{rid}.npz"
    if out.exists():
        return rid, "cached"
    gt = GT_CACHE[ds]
    stems = sorted(gt)
    idx = {s: i for i, s in enumerate(stems)}
    preds = json.load(gzip.open(Path(run_dir) / "preds_last.json.gz"))
    by = {}
    for d in preds:
        by.setdefault(str(d["image_id"]), []).append(d)
    C, S, T, I = [], [], [], []
    gcount = np.zeros((len(stems), NC[ds]), np.int32)
    for s in stems:
        g = gt[s]; k = idx[s]
        np.add.at(gcount[k], g[:, 0].astype(int), 1)
        ds_ = sorted(by.get(s, []), key=lambda d: -d["score"])[:cap]
        if not ds_:
            continue
        pb = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in ds_], np.float32)
        pc = np.array([d["category_id"] - 1 for d in ds_]); sc = np.array([d["score"] for d in ds_], np.float32)
        C.append(pc.astype(np.int8)); S.append(sc); T.append(match(pc, pb, g[:, 0], g[:, 1:])); I.append(np.full(len(pc), k, np.int32))
    np.savez_compressed(out, cls=np.concatenate(C), conf=np.concatenate(S), tp=np.concatenate(T), img=np.concatenate(I),
                        gcount=gcount, stems=np.array(stems))
    return rid, "built"


class Table:
    """Sorted detections of one run; map(w) = mAP50-95 under per-image weights w (bootstrap counts or slice masks)."""

    def __init__(self, path):
        z = np.load(path)
        o = np.argsort(-z["conf"], kind="stable")
        cls, tp, img = z["cls"][o], z["tp"][o], z["img"][o]
        self.gcount, self.stems = z["gcount"].astype(float), z["stems"]
        self.nc = self.gcount.shape[1]
        self.n_det = len(cls)
        self.pc = [(tp[cls == c], img[cls == c].astype(np.int32)) for c in range(self.nc)]  # bool keeps memory low  # per-class, confidence-sorted

    def map(self, w=None, return_per_class=False):
        w = np.ones(len(self.stems), np.float32) if w is None else np.asarray(w, np.float32)
        ngt = w @ self.gcount
        x = np.linspace(0, 1, 101); aps = np.full(self.nc, np.nan)
        for c in range(self.nc):
            if ngt[c] <= 0:
                continue
            t, im = self.pc[c]
            if not len(im):
                aps[c] = 0; continue
            ww = w[im][:, None]
            ctp = np.cumsum(ww * t, 0, dtype=np.float32)          # integer-valued weights -> float32 sums are exact
            cfp = np.cumsum(ww, 0, dtype=np.float32) - ctp
            rec = ctp / ngt[c]; prec = ctp / np.maximum(ctp + cfp, 1e-12)
            env = np.flip(np.maximum.accumulate(np.flip(prec, 0), 0), 0)   # precision envelope, all 10 thresholds at once
            a = 0.0
            for j in range(10):
                mrec = np.concatenate([[0.0], rec[:, j], [1.0]]); mpre = np.concatenate([[max(1.0, 0)], env[:, j], [0.0]])
                mpre = np.maximum.accumulate(mpre[::-1])[::-1]
                a += _trap(np.interp(x, mrec, mpre), x)
            aps[c] = a / 10
        m = float(np.nanmean(aps))
        return (m, aps) if return_per_class else m


def _init(ds_list):
    global GT_CACHE
    GT_CACHE = {d: load_gt(d) for d in ds_list}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("run", nargs="?")
    ap.add_argument("--cap", type=int, default=300); ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(TAB), help="table directory (e.g. results/tables100 for a capped set)")
    a = ap.parse_args()
    runs = {}
    for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json")):
        j = json.load(open(p)); runs[j["row"]["run_id"]] = (str(Path(p).parent), j["row"]["dataset"], j)
    if a.cmd == "check":
        d, ds, j = runs[a.run]; _init([ds]); build_one((d, ds, a.cap))
        print(f"{a.run}: table mAP {100 * Table(TAB / f'{a.run}.npz').map():.3f} vs done.json {100 * j['test_last']['map']:.3f}")
    elif a.cmd == "build":
        todo = [(d, ds, a.cap, a.out) for rid, (d, ds, j) in runs.items() if (Path(d) / "preds_last.json.gz").exists() and not (Path(a.out) / f"{rid}.npz").exists()]
        print(len(todo), "tables to build with", a.jobs, "processes", flush=True)
        with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(["bdd", "detrac", "detrac_frame"],)) as ex:
            for k, (rid, st) in enumerate(ex.map(build_one, todo, chunksize=1)):
                if k % 20 == 0: print(k, rid, st, flush=True)
