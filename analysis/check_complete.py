"""Completeness check: every manifest row must have done.json, per-image test predictions and a code hash.

Usage: python analysis/check_complete.py [--allow-missing]
Exit status 1 if any scheduled run is incomplete (unless --allow-missing).
"""
import argparse, collections, csv, glob, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--allow-missing", action="store_true"); a = ap.parse_args()

rows = list(csv.DictReader(open(ROOT / "manifests/runs.csv")))
found = collections.defaultdict(list)                      # run_id -> run dirs (retries may duplicate)
for p in glob.glob(str(ROOT / "results/a*_s*/runs/*/done.json")):
    found[os.path.basename(os.path.dirname(p))].append(Path(p).parent)

tot, ok, hashes, problems = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter), []
for r in rows:
    b, rid = r["block"], r["run_id"]; tot[b] += 1
    dirs = found.get(rid, [])
    if not dirs:
        problems.append((b, rid, "no done.json")); continue
    d = max(dirs, key=lambda x: (x / "done.json").stat().st_mtime)    # latest copy is the one analysed
    done = json.load(open(d / "done.json"))
    miss = [m for m, cond in (("preds_last.json.gz", (d / "preds_last.json.gz").exists()),
                              ("git hash", bool(done.get("git"))), ("test metrics", bool(done.get("test_last")))) if not cond]
    if miss:
        problems.append((b, rid, "missing " + ", ".join(miss))); continue
    ok[b] += 1; hashes[b][done["git"]] += 1

print(f"{'block':26s} {'complete':>9s}  code versions")
for b in sorted(tot, key=lambda k: (k.startswith("exploratory"), k)):
    print(f"{b:26s} {ok[b]:4d}/{tot[b]:<4d}  " + ", ".join(f"{h}×{n}" for h, n in hashes[b].most_common()))
print(f"{'TOTAL':26s} {sum(ok.values()):4d}/{sum(tot.values()):<4d}  duplicates (retries): {sum(len(v) > 1 for v in found.values())}")
for b, rid, why in problems:
    print(f"  INCOMPLETE  {b:24s} {rid:28s} {why}")
sys.exit(1 if problems and not a.allow_missing else 0)
