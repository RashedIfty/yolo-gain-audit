"""End-to-end smoke test on coco8 (CPU OK): normal run, module arm, fork, and the data_seed check.
Usage: python tests/smoke_test.py <workdir> [device]"""
import csv, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = Path(sys.argv[1]).resolve(); W.mkdir(parents=True, exist_ok=True)
DEV = sys.argv[2] if len(sys.argv) > 2 else "cpu"
py = sys.executable

# 1) a dataset yaml with a test split (coco8 val reused as test)
from ultralytics.data.utils import check_det_dataset
d = check_det_dataset("coco8.yaml")
data = W / "coco8_test.yaml"
data.write_text(f"path: {d['path']}\ntrain: images/train\nval: images/val\ntest: images/val\nnames: {d['names']}\n")

# 2) the data_seed patch changes the shuffle order; `seed` alone does not
probe = r'''
import sys, torch; sys.path.insert(0, "%s")
from run_job import patch_data_seed
ds = sys.argv[2]
if ds != "-": patch_data_seed(ds)
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.torch_utils import init_seeds
init_seeds(int(sys.argv[1]))
cfg = get_cfg(DEFAULT_CFG, dict(imgsz=64, data="coco8.yaml"))
dset = build_yolo_dataset(cfg, check_det_dataset("coco8.yaml")["train"], 2, check_det_dataset("coco8.yaml"), mode="train")
dl = build_dataloader(dset, 1, 0, shuffle=True)
print([b["im_file"][0][-6:-4] for _, b in zip(range(12), dl)])
''' % (ROOT / "src")
def order(seed, ds):
    return subprocess.run([py, "-c", probe, str(seed), ds], capture_output=True, text=True).stdout.strip().splitlines()[-1]
o = {k: order(*k) for k in [(1, "-"), (2, "-"), (1, "11"), (1, "12"), (2, "11")]}
res = {"seed_changes_order(default)": o[(1, "-")] != o[(2, "-")],
       "data_seed_changes_order": o[(1, "11")] != o[(1, "12")],
       "data_seed_reproducible_across_seed": o[(1, "11")] == o[(2, "11")]}
print("ORDER CHECK", json.dumps(res))

# 3) manifest with three jobs
m = W / "manifest.csv"
base = dict(data=str(data), epochs=2, imgsz=128, batch=4, workers=0, seed=1, data_seed="", deterministic=0, cache="",
            save_period=1, init="coco", eval_epochs=1, extras=1, keep_epochs="0", parent="", fork_epoch="")
rows = [dict(base, run_id="b_s1", kind="train", arm="baseline", model_yaml=f"{ROOT}/configs/models/yolo11n-baseline.yaml"),
        dict(base, run_id="se_s1", kind="train", arm="se", model_yaml=f"{ROOT}/configs/models/yolo11n-se.yaml", extras=0),
        dict(base, run_id="b_s1_fork0_d7", kind="fork", arm="baseline", model_yaml="", parent="b_s1", fork_epoch=0,
             data_seed=7, extras=0, eval_epochs=0)]
with open(m, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
for r in rows:
    p = subprocess.run([py, str(ROOT / "src/run_job.py"), "--manifest", str(m), "--run_id", r["run_id"],
                        "--out", str(W / "runs"), "--device", DEV], capture_output=True, text=True)
    ok = (W / "runs" / r["run_id"] / "done.json").exists()
    print(r["run_id"], "OK" if ok else "FAILED", p.stdout.strip().splitlines()[-1:] if ok else p.stderr[-1500:])
r = json.load(open(W / "runs/b_s1/done.json"))
print("keys", sorted(r), "transferred", r["transferred"], "by_epoch", r["test_by_epoch"])
import numpy as np
z = np.load(W / "runs/b_s1/preds_last.npz"); print("pred images", len(z.files))
