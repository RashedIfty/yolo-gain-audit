"""Interim summary of all RQs from results/a*_s*/runs/*/done.json (run-level statistics; no image bootstrap).
Usage: python analysis/interim.py  -> prints tables, writes results/interim.json"""
import collections, csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import stats as S

ROOT = os.path.join(os.path.dirname(__file__), "..")
man = {r["run_id"]: r for r in csv.DictReader(open(f"{ROOT}/manifests/runs.csv"))}
J = {}
for p in glob.glob(f"{ROOT}/results/a*_s*/runs/*/done.json"):
    j = json.load(open(p)); J[j["row"]["run_id"]] = j
m = lambda j: 100 * j["test_last"]["map"]
out = {"done": len(J), "scheduled": sum(1 for r in man.values() if r["account"])}
print(f"jobs done {len(J)} / {out['scheduled']} scheduled (+{sum(1 for r in man.values() if not r['account'])} unscheduled)")


def arm(ds, a, blocks=("noise_floor", "modules", "fork_parent")):
    return [m(j) for j in J.values() if j["row"]["dataset"] == ds and j["row"]["arm"] == a and j["row"]["block"] in blocks]


# RQ1 noise floor and variance sources
out["noise"] = {}
for ds in ("bdd", "detrac"):
    b = arm(ds, "baseline"); sd = S.seed_sd(b); lo, hi = S.sd_ci(b)
    out["noise"][ds] = dict(n=len(b), mean=float(np.mean(b)), sd=sd, sd_lo=lo, sd_hi=hi, mde5=S.mde(sd, 5), mde3=S.mde(sd, 3),
                            best_of_5=S.expected_max(5) * sd, seeds_for_02=S.seeds_needed(sd, 0.2), seeds_for_05=S.seeds_needed(sd, 0.5))
    print(f"[RQ1] {ds}: n={len(b)} mean={np.mean(b):.2f} SD={sd:.3f} ({lo:.3f}-{hi:.3f}) MDE5={S.mde(sd,5):.2f} best-of-5=+{S.expected_max(5)*sd:.2f}")
vs = {k: arm("bdd", "baseline", (k,)) for k in ("var_init", "var_data", "var_nondet")}
out["var_sources"] = {k: dict(n=len(v), sd=S.seed_sd(v) if len(v) > 1 else None) for k, v in vs.items()}
print("[RQ1] variance sources (BDD):", {k: (v["n"], None if v["sd"] is None else round(v["sd"], 3)) for k, v in out["var_sources"].items()})

# RQ2 module effects
out["modules"] = {}
for ds in ("bdd", "detrac"):
    b = arm(ds, "baseline"); rs = []
    for a in ("se", "cbam", "eca", "coordatt", "simam", "ema", "bifpn", "p2"):
        x = arm(ds, a)
        if len(x) >= 2:
            w = S.welch(b, x); rs.append(dict(arm=a, n=len(x), delta=w["delta"], lo=w["lo"], hi=w["hi"], p=w["p"], tost=S.tost(b, x, 0.5)))
    for r, h in zip(rs, S.holm([r["p"] for r in rs])):
        r["holm"] = float(h)
        flag = "SIG" if h < 0.05 else ("EQUIV" if r["tost"] < 0.05 else "inconclusive")
        print(f"[RQ2] {ds:6s} {r['arm']:9s} n={r['n']} Δ={r['delta']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] Holm p={h:.3f} TOST p={r['tost']:.3f} -> {flag}")
    out["modules"][ds] = rs

# RQ3 null-gain (post hoc, baseline vs baseline): best-of-k seeds and test-set epoch selection
b = [j for j in J.values() if j["row"]["block"] == "noise_floor" and j["row"]["dataset"] == "bdd"]
rng = np.random.default_rng(0); vals = np.array([m(j) for j in b])
if len(vals) >= 10:
    gains = {k: float(np.mean([rng.choice(vals, k, replace=False).max() - rng.choice(vals) for _ in range(5000)])) for k in (1, 3, 5)}
    out["nullgain_bestofk_bdd"] = gains; print("[RQ3] BDD expected 'gain' of best-of-k seeds vs one seed:", {k: round(v, 3) for k, v in gains.items()})
ep = [j for j in b if j.get("test_by_epoch")]
if ep:
    sel = [max(100 * max(j["test_by_epoch"].values()), m(j)) - m(j) for j in ep]  # final epoch is a candidate too
    out["nullgain_test_epoch_bdd"] = float(np.mean(sel)); print(f"[RQ3] BDD selecting the best epoch on test adds {np.mean(sel):+.3f} on average (n={len(ep)})")
tta = [100 * j["test_tta"] - m(j) for j in b if j.get("test_tta") is not None]
if tta:
    print(f"[RQ3] BDD TTA changes mAP by {np.mean(tta):+.3f} (n={len(tta)})")

# RQ4 leakage
lk = {a: arm("detrac_frame", a, ("leakage",)) for a in ("baseline", "cbam", "p2")}
out["leakage"] = {a: dict(n=len(v), frame=float(np.mean(v)) if v else None, seq=float(np.mean(arm("detrac", a))) if arm("detrac", a) else None) for a, v in lk.items()}
for a, d in out["leakage"].items():
    if d["frame"] and d["seq"]:
        print(f"[RQ4] {a}: frame {d['frame']:.2f} vs sequence {d['seq']:.2f} -> +{d['frame']-d['seq']:.2f}")

# RQ4 fork estimator: SD of forks per parent and fork point vs the true seed SD
fk = collections.defaultdict(list)
for j in J.values():
    r = j["row"]
    if r["kind"] == "fork":
        fk[(r["dataset"], r["parent"], r["fork_epoch"])].append(m(j))
out["forks"] = {}
for ds in ("bdd", "detrac"):
    true = out["noise"][ds]["sd"]
    for e in sorted({k[2] for k in fk if k[0] == ds}, key=int):
        sds = [S.seed_sd(v) for k, v in fk.items() if k[0] == ds and k[2] == e and len(v) >= 3 and "baseline" in k[1]]
        if sds:
            c = S.fork_calibrate(sds, true)
            out["forks"][f"{ds}_e{e}"] = dict(parents=len(sds), mean_fork_sd=float(np.mean(sds)), true_sd=true, c=c)
            print(f"[RQ4] fork {ds} epoch {e}: {len(sds)} parents, mean fork SD {np.mean(sds):.3f} vs seed SD {true:.3f} -> c={c:.2f}")
json.dump(out, open(f"{ROOT}/results/interim.json", "w"), indent=1, default=float)
