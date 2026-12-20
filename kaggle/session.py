"""Kaggle session driver: run this account/session's jobs as two GPU queues in parallel.

In a Kaggle notebook cell (GPU T4 x2, internet on for the first pip/weights download):
  !python /kaggle/input/<code-dataset>/kaggle/session.py --account 1 --session 1 \
      --data_root /kaggle/input/<data-dataset> --out /kaggle/working/runs
Stops launching new jobs once a job would not finish before --budget_h (default 11.3 h of the 12 h limit).
"""
import argparse, csv, json, os, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--account", required=True); ap.add_argument("--session", required=True)
ap.add_argument("--manifest", default=str(ROOT / "manifests/runs.csv"))
ap.add_argument("--data_root", required=True); ap.add_argument("--out", default="/kaggle/working/runs")
ap.add_argument("--budget_h", type=float, default=11.3); ap.add_argument("--run_hours", type=float, default=None)
a = ap.parse_args()
T0 = time.time()
rows = [r for r in csv.DictReader(open(a.manifest)) if r["account"] == a.account and r["session"] == a.session]
rh = a.run_hours or float(__import__("yaml").safe_load(open(ROOT / "configs/exp.yaml"))["run_hours"])
log = Path(a.out) / f"session_a{a.account}_s{a.session}.jsonl"
Path(a.out).mkdir(parents=True, exist_ok=True)
lock = threading.Lock()


def worker(gpu):
    q = sorted((r for r in rows if r["gpu"] == str(gpu)), key=lambda r: int(r["order"]))
    for r in q:
        if (Path(a.out) / r["run_id"] / "done.json").exists():
            continue
        need = float(r["cost"]) * rh * 1.1
        if (time.time() - T0) / 3600 + need > a.budget_h:
            ev = dict(run_id=r["run_id"], status="deferred_time")
        else:
            t = time.time()
            env = dict(os.environ)
            p = subprocess.run([sys.executable, str(ROOT / "src/run_job.py"), "--manifest", a.manifest,
                                "--run_id", r["run_id"], "--out", a.out, "--data_root", a.data_root, "--device", str(gpu)],
                               env=env, capture_output=True, text=True)
            ok = (Path(a.out) / r["run_id"] / "done.json").exists()
            ev = dict(run_id=r["run_id"], status="ok" if ok else "failed", hours=round((time.time() - t) / 3600, 3),
                      tail=None if ok else p.stderr[-2000:])
        with lock:
            open(log, "a").write(json.dumps(ev) + "\n")
            print(json.dumps({k: v for k, v in ev.items() if k != "tail"}), flush=True)


# fetch every pretrained weight file once, before the two GPU queues start: concurrent first downloads of the same file
# into the shared working directory raced and left a truncated file ("checkpoint file is corrupted")
need = sorted({r.get("coco_weights") or "yolo11n.pt" for r in rows} | {"yolo11n.pt"})
for w in need:
    for attempt in range(3):
        p = subprocess.run([sys.executable, "-c", f"from ultralytics import YOLO; YOLO('{w}')"], capture_output=True, text=True)
        if p.returncode == 0: break
        Path(w).unlink(missing_ok=True)
    print(json.dumps({"prefetch": w, "ok": p.returncode == 0}), flush=True)
th = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
[t.start() for t in th]; [t.join() for t in th]
print(f"session finished in {(time.time() - T0) / 3600:.2f} h")
