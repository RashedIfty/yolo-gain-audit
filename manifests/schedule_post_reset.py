"""Schedule every pending post-reset job (session P1 rows and unscheduled exploratory rows) into sessions P1, P2, ...
on all accounts, using per-run hour estimates measured in session 1 (BDD100K 1.14 h, UA-DETRAC 0.56 h per 12 epochs).
The 'cost' column is rewritten in hours, so launch sessions with --run_hours 1.0.
Usage: python manifests/schedule_post_reset.py [--cap 7.0] [--accounts 1,2,3,4]"""
import argparse, csv, glob, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=float, default=7.0); ap.add_argument("--accounts", default="1,2,3,4")
a = ap.parse_args()
H = {"bdd": 1.14, "detrac": 0.56, "detrac_frame": 0.57}
rows = list(csv.DictReader(open(ROOT / "manifests/runs.csv")))
done = {os.path.basename(os.path.dirname(p)) for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))}


def est(r):
    h = H[r["dataset"]] * int(r["epochs"]) / 12
    if r["arm"].startswith("s") and r["arm"] in ("sbaseline", "sema", "sp2"):
        h *= 1.9  # YOLO11s: estimate; the session time guard defers anything that would not finish
    return round(h, 3)


pending = [r for r in rows if r["run_id"] not in done and (r["session"].startswith("P") or not r["account"])]
for r in pending:
    r["cost"] = str(est(r)); r.update(account="", session="", gpu="", order="")
order = {"replication": 0, "exploratory_scratch": 1, "exploratory_convergence": 2, "exploratory_placement": 3,
         "exploratory_scale": 4, "exploratory_power": 5}
pending.sort(key=lambda r: (order.get(r["block"], 9), -float(r["cost"])))
accts = a.accounts.split(","); sess = 1; queues = []
def new_session(k):
    return [dict(account=acc, session=f"P{k}", gpu=g, load=0.0) for acc in accts for g in (0, 1)]
queues = new_session(1)
for r in pending:
    h = float(r["cost"])
    q = min((q for q in queues if q["load"] + h <= a.cap), key=lambda q: q["load"], default=None)
    if q is None:
        sess += 1; queues += new_session(sess)
        q = min((q for q in queues if q["load"] + h <= a.cap), key=lambda q: q["load"])
    r.update(account=q["account"], session=q["session"], gpu=str(q["gpu"]), order=str(int(q["load"] * 1000)))
    q["load"] += h
with open(ROOT / "manifests/runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
tot = sum(float(r["cost"]) for r in pending)
print(f"{len(pending)} pending jobs, {tot:.1f} GPU-h, in sessions P1..P{sess}")
for k in range(1, sess + 1):
    loads = [round(q["load"], 1) for q in queues if q["session"] == f"P{k}"]
    print(f"  P{k}: per-GPU load {loads} (max {max(loads)} h)")
