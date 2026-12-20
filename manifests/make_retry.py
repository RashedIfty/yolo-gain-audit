"""Reassign unfinished jobs of completed sessions (+ unscheduled exploratory rows) to retry sessions on accounts with spare quota.
Pre-registered rule: each failed or unfinished job is retried once with its original manifest row (same seeds and settings).
Usage: python manifests/make_retry.py --finished 1:1,1:2,2:1,2:2,3:1,3:2,3:3,4:1,4:2 --capacity 3:8,4:5 --session R1
Rewrites manifests/runs.csv: retried rows get account/session/gpu/order of the retry queue; the originals are kept in orig_*."""
import argparse, csv, glob, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--finished", required=True); ap.add_argument("--capacity", required=True)
ap.add_argument("--session", default="R1"); ap.add_argument("--run_hours", type=float, default=0.9)
a = ap.parse_args()
fin = {tuple(x.split(":")) for x in a.finished.split(",")}
cap = {k: float(v) for k, v in (x.split(":") for x in a.capacity.split(","))}
rows = list(csv.DictReader(open(ROOT / "manifests/runs.csv")))
done = {os.path.basename(os.path.dirname(p)) for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))}
for r in rows:
    r.setdefault("orig_account", r["account"]); r.setdefault("orig_session", r["session"])
todo = [r for r in rows if r["run_id"] not in done and ((r["account"], r["session"]) in fin or not r["account"])]
by = {r["run_id"]: r for r in todo}
groups = []
for r in todo:  # a parent and its forks travel together; a fork whose parent is done can go alone (checkpoint is not kept across sessions -> skip)
    if r["kind"] == "fork":
        continue
    g = [r] + [f for f in todo if f["kind"] == "fork" and f["parent"] == r["run_id"]]
    groups.append(g)
orphan = [f for f in todo if f["kind"] == "fork" and f["parent"] not in by]
groups.sort(key=lambda g: (int(g[0]["priority"]), -sum(float(x["cost"]) for x in g)))
queues = [dict(account=acc, gpu=g, load=0.0, cap=h) for acc, h in cap.items() for g in (0, 1)]
placed, left = 0, []
for g in groups:
    h = sum(float(x["cost"]) for x in g) * a.run_hours
    q = min(queues, key=lambda q: q["load"] / q["cap"])
    if q["load"] + h > q["cap"]:
        left += g; continue
    for i, x in enumerate(g):
        x.update(account=q["account"], session=a.session, gpu=str(q["gpu"]), order=str(int(q["load"] * 1000) + i))
    q["load"] += h; placed += len(g)
with open(ROOT / "manifests/runs.csv", "w", newline="") as f:
    fn = list(rows[0].keys()) + [k for k in ("orig_account", "orig_session") if k not in rows[0]]
    w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
print(f"retry candidates {len(todo)}; placed {placed} in session {a.session}; left for later {len(left)}: {[x['run_id'] for x in left]}")
print("orphan forks (parent done, checkpoint not available -> need parent rerun or drop):", [x["run_id"] for x in orphan])
for q in queues:
    print(f"  account {q['account']} gpu {q['gpu']}: {q['load']:.1f}/{q['cap']} h")
