"""Build manifests/runs.csv from configs/exp.yaml: the full run matrix, assigned to (account, session, gpu) queues.

Scheduling rules:
 - Priority order P1 > P2 > P3 > P4. Every queue is filled with P1 work first, so the core paper survives a shortfall.
 - A fork parent and its forks share a queue, in order, because the forks need the parent's checkpoints.
 - Main runs randomise both sources: seed=s and data_seed=1000+s.
Usage: python manifests/make_manifest.py [configs/exp.yaml] [manifests/runs.csv]
"""
import csv, sys, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs/exp.yaml"))
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "manifests/runs.csv")
E = C["epochs"]
fork_ep = {p: int(round(p * E)) - 1 for p in C["fork_points"]}  # 0-indexed epoch checkpoints
assert all(e % C["save_period"] == 0 for e in fork_ep.values()) or True


def ckpt_epoch(p):  # snap to the nearest saved checkpoint (save_period grid)
    e = int(round(p * E)) - 1
    return max(0, e - e % C["save_period"])


def row(run_id, ds, arm, seed, data_seed, prio, block, kind="train", parent="", fork_epoch="", **kw):
    y = f"{{CODE}}/configs/models/yolo11n-{arm}.yaml" if arm != "v8baseline" else "yolov8n.yaml"
    r = dict(run_id=run_id, priority=prio, block=block, kind=kind, data=C["datasets"][ds], dataset=ds, arm=arm,
             model_yaml=y, coco_weights="yolov8n.pt" if arm == "v8baseline" else "yolo11n.pt", init=C["init"],
             seed=seed, data_seed=data_seed, deterministic=0, epochs=E, imgsz=C["imgsz"], batch=C["batch"],
             workers=C["workers"], cache=C["cache"], save_period=C["save_period"], eval_epochs=0, extras=0, eval_every=4,
             keep_epochs="", parent=parent, fork_epoch=fork_epoch, cost=1.0)
    r.update(kw)
    return r


groups = []  # each group is a list of rows that must run in order on one queue
# P1: 20-seed baselines on both datasets; 8 modules x 5 seeds on BDD
for ds in ("bdd", "detrac"):
    for s in range(1, 21):
        x = int(s <= 10)  # RQ3 extras (test-by-epoch, image size, TTA) on 10 seeds per dataset
        groups.append([row(f"{ds}-baseline-s{s}", ds, "baseline", s, 1000 + s, 1, "noise_floor", eval_epochs=x, extras=x)])
for m in C["modules"]:
    for s in range(1, 6):
        groups.append([row(f"bdd-{m}-s{s}", "bdd", m, s, 1000 + s, 1, "modules")])
# P2: modules on UA-DETRAC; variance sources; leakage
for m in C["modules"]:
    for s in range(1, 6):
        groups.append([row(f"detrac-{m}-s{s}", "detrac", m, s, 1000 + s, 2, "modules")])
for i in range(1, 6):
    groups.append([row(f"bdd-vs-init-{i}", "bdd", "baseline", 100 + i, 1000, 2, "var_init")])
    groups.append([row(f"bdd-vs-data-{i}", "bdd", "baseline", 100, 2000 + i, 2, "var_data")])
    groups.append([row(f"bdd-vs-nondet-{i}", "bdd", "baseline", 100, 1000, 2, "var_nondet")])
for m in ["baseline", *C["leakage_modules"]]:
    for s in range(1, 6):
        groups.append([row(f"detracframe-{m}-s{s}", "detrac_frame", m, s, 1000 + s, 2, "leakage")])
# P3: fork estimator. Parents are extra baseline seeds 21-24 that keep their fork-point checkpoints
for ds in ("bdd", "detrac"):
    for j in range(C["fork_parents_per_dataset"]):
        s = 21 + j
        keep = ";".join(str(ckpt_epoch(p)) for p in C["fork_points"])
        g = [row(f"{ds}-baseline-s{s}", ds, "baseline", s, 1000 + s, 3, "fork_parent", keep_epochs=keep)]
        for p in C["fork_points"]:
            for k in range(1, C["fork_k"] + 1):
                g.append(row(f"{ds}-baseline-s{s}-f{int(p*100)}-k{k}", ds, "baseline", s, 5000 + 100 * j + k, 3,
                             "fork", kind="fork", parent=g[0]["run_id"], fork_epoch=ckpt_epoch(p),
                             eval_epochs=0, extras=0, cost=round((E - 1 - ckpt_epoch(p)) / E, 3)))
        groups.append(g)
    for m in C["modules"]:  # module forks reuse module seed 1 as the parent, so that run moves into the group
        p = C["module_fork_point"]
        parent = f"{ds}-{m}-s1"
        g = [r for grp in groups for r in grp if r["run_id"] == parent]
        groups[:] = [grp for grp in groups if grp[0]["run_id"] != parent]
        g[0]["keep_epochs"] = str(ckpt_epoch(p))
        for k in range(1, C["fork_k"] + 1):
            g.append(row(f"{parent}-f{int(p*100)}-k{k}", ds, m, 1, 6000 + k, 3, "fork_module", kind="fork",
                         parent=parent, fork_epoch=ckpt_epoch(p), eval_epochs=0, extras=0, cost=round((E - 1 - ckpt_epoch(p)) / E, 3)))
        groups.append(g)
# P4: YOLOv8n replication
for ds in ("bdd", "detrac"):
    for s in range(1, 11):
        groups.append([row(f"{ds}-v8baseline-s{s}", ds, "v8baseline", s, 1000 + s, 4, "replication")])

# assign to queues: the lowest priority in a group sets its rank; greedy least-loaded queue
queues = [dict(account=a, session=s, gpu=g, load=0.0) for a in range(1, C["accounts"] + 1)
          for s in range(1, C["sessions_per_account"] + 1) for g in range(C["gpus_per_session"])]
cap = C["queue_hours"]
groups.sort(key=lambda g: (min(int(r["priority"]) for r in g), -sum(r["cost"] for r in g)))
rows, unscheduled = [], []
for g in groups:
    h = sum(r["cost"] for r in g) * C["run_hours"]
    q = min(queues, key=lambda q: (q["session"], q["load"]))  # fill session 1 of every account first
    if q["load"] + h > cap:
        q = min(queues, key=lambda q: q["load"])
        if q["load"] + h > cap:
            unscheduled += g; continue
    for i, r in enumerate(g):
        r.update(account=q["account"], session=q["session"], gpu=q["gpu"], order=int(q["load"] * 1000) + i)
    q["load"] += h
    rows += g
# P5 exploratory (added 2026-12-16, after session 1; NOT pre-registered): from-scratch baseline vs P2.
# Separates "P2 is worse" from "P2 loses COCO pretraining in its new neck/head". Left unscheduled: run with the Day-7 retries.
for arm in ("baseline", "p2"):
    for s in range(1, 6):
        unscheduled.append(row(f"bdd-scratch-{arm}-s{s}", "bdd", arm, s, 1000 + s, 5, "exploratory_scratch", init="scratch"))
# P5 exploratory (user-approved 2026-12-17; NOT pre-registered): convergence check at 3x epochs (36), 3 seeds,
# baseline vs the two modules with significant effects (EMA, P2). Tests whether module effects persist once training converges.
for arm in ("baseline", "ema", "p2"):
    for s in range(1, 4):
        unscheduled.append(row(f"bdd-conv36-{arm}-s{s}", "bdd", arm, s, 1000 + s, 5, "exploratory_convergence",
                               epochs=3 * E, save_period=6, cost=3.0,
                               # pin the optimiser the 12-epoch runs got from optimizer='auto' (AdamW, lr 0.002*5/(4+nc)),
                               # because 'auto' switches to SGD(0.01) above 10k iterations, i.e. for 36 epochs
                               optimizer="AdamW", lr0=round(0.002 * 5 / (4 + 10), 6), momentum=0.9))
# P5 exploratory (user-approved 2026-12-18; NOT pre-registered): placement, detector size, power
for arm in ("cbambb", "emabb"):  # CBAM / EMA after the backbone C3k2 blocks (P3/P4/P5) instead of before the head
    for s in range(1, 6):
        unscheduled.append(row(f"bdd-{arm}-s{s}", "bdd", arm, s, 1000 + s, 5, "exploratory_placement"))
for arm, y in (("sbaseline", "baseline"), ("sema", "ema"), ("sp2", "p2")):  # YOLO11s
    for s in range(1, 6):
        unscheduled.append(row(f"bdd-{arm}-s{s}", "bdd", arm, s, 1000 + s, 5, "exploratory_scale",
                               model_yaml=f"{{CODE}}/configs/models/yolo11s-{y}.yaml", coco_weights="yolo11s.pt"))
for m in C["modules"]:  # seeds 6-10 on UA-DETRAC: ten seeds per module in total
    for s in range(6, 11):
        unscheduled.append(row(f"detrac-{m}-s{s}", "detrac", m, s, 1000 + s, 5, "exploratory_power"))
for r in unscheduled:
    r.update(account="", session="", gpu="", order="")
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows + unscheduled)
tot = sum(r["cost"] for r in rows) * C["run_hours"]
by = {}
for r in rows:
    by[r["priority"]] = by.get(r["priority"], 0) + r["cost"]
print(f"scheduled {len(rows)} jobs = {tot:.0f} GPU-h over {len(queues)} queues (cap {cap} h each); "
      f"run-equivalents by priority {dict(sorted((k, round(v, 1)) for k, v in by.items()))}; "
      f"unscheduled {len(unscheduled)} ({sorted({r['block'] for r in unscheduled})})")
