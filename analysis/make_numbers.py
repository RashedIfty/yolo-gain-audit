"""Write paper/numbers.tex: every number quoted in the text, as LaTeX macros generated from results/final/final.json and the
literature audit, so re-running the analysis updates the manuscript. Usage: python analysis/make_numbers.py"""
import json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results/final/final.json"))
lit = json.load(open(ROOT / "results/lit_audit/papers.json"))
ft = json.load(open(ROOT / "results/lit_audit/fulltext_adjudicated.json"))
off = json.load(open(ROOT / "results/final/offset.json"))
M = {}
W = "Zero One Two Three Four Five Six Seven Eight Nine".split()
def put(name, val, fmt="{:.2f}"):
    name = re.sub(r"\d", lambda m: W[int(m.group())], name)
    assert re.fullmatch(r"[A-Za-z]+", name), name
    M[name] = fmt.format(val) if not isinstance(val, str) else val
D = {"bdd": "Bdd", "detrac": "Detrac"}
for ds, k in D.items():
    n = R["noise"][ds]
    put(f"N{k}", n["n"], "{}"); put(f"Mean{k}", n["mean"]); put(f"SD{k}", n["sd"], "{:.3f}")
    put(f"SDlo{k}", n["sd_lo"], "{:.3f}"); put(f"SDhi{k}", n["sd_hi"], "{:.3f}")
    put(f"MDEfive{k}", n["mde"]["5"]); put(f"MDEten{k}", n["mde"]["10"]); put(f"MDEthree{k}", n["mde"]["3"])
    put(f"SeedsHalf{k}", n["seeds_for"]["0.5"], "{}"); put(f"SeedsTenth{k}", n["seeds_for"]["0.1"], "{}")
    put(f"BestFive{k}", n["best_of"]["5"])
    for r in R["modules"][ds]:
        a = re.sub(r"[^A-Za-z]", "", r["arm"]).capitalize()
        put(f"D{a}{k}", r["delta"], "{:+.2f}"); put(f"Lo{a}{k}", r["ci_seed"][0], "{:+.2f}"); put(f"Hi{a}{k}", r["ci_seed"][1], "{:+.2f}")
        put(f"Holm{a}{k}", r["holm"], "{:.3f}"); put(f"RawP{a}{k}", r["p"], "{:.3f}")
        put(f"HolmDs{a}{k}", r.get("holm_per_dataset", r["holm"]), "{:.3f}")   # sensitivity: correction within one dataset
    v = [r["verdict"] for r in R["modules"][ds]]
    put(f"NEquiv{k}", v.count("equivalent"), "{}"); put(f"NDiff{k}", v.count("different"), "{}"); put(f"NIncon{k}", v.count("inconclusive"), "{}")
    ng = R["nullgain"][ds]
    put(f"NullAll{k}", ng["all"][0], "{:+.2f}"); put(f"NullNoMetric{k}", ng["no_metric"][0], "{:+.2f}"); put(f"NullNone{k}", ng["none"][0], "{:+.2f}")
    put(f"NullShareAll{k}", 100 * ng["all"][2], "{:.0f}")
    for f, x in ng["shapley"].items():
        put(f"Shap{f.capitalize().replace('5', 'Five')}{k}", x, "{:+.2f}")
    put(f"Off{k}", off[ds]["offset_mean"], "{:+.3f}"); put(f"OffSD{k}", off[ds]["offset_sd"], "{:.3f}")
for s, k in (("var_init", "Init"), ("var_data", "Data"), ("var_nondet", "Nondet")):
    put(f"Var{k}", R["var_sources"][s]["sd"], "{:.3f}"); put(f"NVar{k}", R["var_sources"][s]["n"], "{}")
put("InitShare", 100 * (R["var_sources"]["var_init"]["sd"] / R["noise"]["bdd"]["sd"]) ** 2, "{:.0f}")
for m, v in R["leakage"].items():
    if isinstance(v, dict):
        a = m.capitalize(); put(f"Leak{a}", v["delta"], "{:+.1f}"); put(f"LeakFrame{a}", v["frame"]); put(f"LeakSeq{a}", v["seq"])
for m in ("cbam", "p2"):
    if f"{m}_effect_frame" in R["leakage"]:
        put(f"LeakEff{m.capitalize()}", R["leakage"][f"{m}_effect_frame"], "{:+.2f}")
for k, v in R["forks"].items():
    put("ForkC" + k.replace("_e", "E").replace("bdd", "Bdd").replace("detrac", "Detrac"), v["c"])
for k, v in R["fork_coverage"].items():
    if v["coverage"] is not None:
        put("Cov" + "".join(p.capitalize() for p in k.split("_")).replace("Lodo", "LODO"), 100 * v["coverage"], "{:.0f}")
for k, v in R["slices"].items():
    put("SliceSD" + re.sub(r"[^A-Za-z]", "", k).capitalize(), v["sd"], "{:.3f}")
claims = np.array([r["max_claim"] for r in lit if r.get("max_claim") is not None])
put("LitN", len(lit), "{:,}"); put("LitClaimN", len(claims), "{}"); put("LitClaimMed", float(np.median(claims)), "{:.1f}")
put("LitClaimQone", float(np.quantile(claims, 0.25)), "{:.1f}"); put("LitClaimQthree", float(np.quantile(claims, 0.75)), "{:.1f}")
put("LitBelowMDEDetrac", 100 * float(np.mean(claims <= R["noise"]["detrac"]["mde"]["5"])), "{:.0f}")
import csv as _csv
man = ROOT / "results/lit_audit/check_all_120_done.csv"
if man.exists():  # full manual reading of all sampled papers (the primary measure); the automatic screen is the validation
    rows = {r["openalex_id"]: r["reports_variability"].strip() for r in _csv.DictReader(open(man, encoding="utf-8-sig"))}
    k = sum(v == "1" for v in rows.values()); n = sum(v in ("0", "1") for v in rows.values())
    auto = {x["id"]: int(x["adjudicated"]) for x in ft}
    pairs = [(auto[i], int(v)) for i, v in rows.items() if v in ("0", "1") and i in auto]
    agree = sum(a == b for a, b in pairs); po = agree / len(pairs)
    pa, pb = sum(a for a, _ in pairs) / len(pairs), sum(b for _, b in pairs) / len(pairs)
    pe = pa * pb + (1 - pa) * (1 - pb)
    put("LitAgree", agree, "{}"); put("LitAgreeN", len(pairs), "{}"); put("LitKappaAuto", (po - pe) / (1 - pe), "{:.2f}")
else:
    k = sum(x["adjudicated"] for x in ft); n = len(ft)
if man.exists():   # raw rule (before manual removal of false positives) against the manual reading
    rawp = [(int(x["auto"]), int(rows[x["id"]])) for x in ft if rows.get(x["id"]) in ("0", "1")]
    ra = sum(a == b for a, b in rawp); po_r = ra / len(rawp)
    pa_r, pb_r = sum(a for a, _ in rawp) / len(rawp), sum(b for _, b in rawp) / len(rawp)
    pe_r = pa_r * pb_r + (1 - pa_r) * (1 - pb_r)
    put("LitAgreeRaw", ra, "{}"); put("LitKappaRaw", (po_r - pe_r) / (1 - pe_r), "{:.2f}")
put("LitFTN", n, "{}"); put("LitFTVar", k, "{}"); put("LitFTVarPct", 100 * k / n, "{:.1f}")
from statsmodels.stats.proportion import proportion_confint
lo, hi = proportion_confint(k, n, method="wilson"); put("LitFTlo", 100 * lo, "{:.1f}"); put("LitFThi", 100 * hi, "{:.1f}")
put("LitFTFlag", sum(x["auto"] for x in ft), "{}"); put("LitFTFalsePos", sum(x["auto"] and not x["adjudicated"] for x in ft), "{}")
for cname, key in (("rider", "Rider"), ("motorcycle", "Motorcycle"), ("bicycle", "Bicycle"), ("car", "Car"), ("pedestrian", "Pedestrian")):
    put(f"ClassSD{key}", R["per_class_sd"][cname]["sd"], "{:.2f}"); put(f"ClassAP{key}", R["per_class_sd"][cname]["mean"], "{:.1f}")
for ds, k in (("bdd", "Bdd"), ("detrac", "Detrac")):
    for f, v in R["nullgain"][ds]["single"].items():
        put(f"NullSingle{f.capitalize().replace('5', 'Five')}{k}", max(v[0], 0.0), "{:+.2f}")
    w = [r["ci_seed"][1] - r["ci_seed"][0] for r in R["modules"][ds] if r["arm"] != "p2"]
    put(f"CIWidth{k}", sum(w) / len(w), "{:.2f}")
    p2 = next(r for r in R["modules"][ds] if r["arm"] == "p2")
    put(f"PRel{k}", abs(100 * p2["delta"] / R["noise"][ds]["mean"]), "{:.1f}"); put(f"PAbs{k}", abs(p2["delta"]), "{:.2f}")
from scipy.stats import norm as _norm
for ds, k in (("bdd", "Bdd"), ("detrac", "Detrac")):
    sd = R["noise"][ds]["sd"]
    put(f"SingleRunRange{k}", 1.96 * np.sqrt(2) * sd, "{:.2f}")            # 95% range of a null single-run difference
    put(f"PNullHalfOne{k}", 100 * _norm.sf(0.5 / (np.sqrt(2) * sd)), "{:.0f}")   # P(null single-run 'gain' > 0.5)
    put(f"PNullHalfFive{k}", 100 * _norm.sf(0.5 / (sd * np.sqrt(2 / 5))), "{:.0f}")
import glob as _g
_runs = [json.load(open(p))["row"] for p in _g.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))]
_main = [json.load(open(q)) for q in _g.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))]
_main = [j["total_seconds"] / 3600 for j in _main if j["row"]["kind"] == "train" and j["row"]["dataset"] == "bdd"
         and j["row"]["block"] in ("noise_floor", "modules") and j["row"].get("extras", "0") != "1"]
put("RunHours", float(np.mean(_main)), "{:.2f}"); put("PairHours", 10 * float(np.mean(_main)), "{:.0f}")
put("NRunsTrain", sum(r["kind"] == "train" and r["arm"] != "v8baseline" for r in _runs), "{}"); put("NRunsFork", sum(r["kind"] == "fork" for r in _runs), "{}")
put("SDRatio", R["noise"]["detrac"]["sd"] / R["noise"]["bdd"]["sd"], "{:.0f}")
from scipy import stats as _st
def _mde_unequal(s, n1, n2):   # exact noncentral-t MDE for the Welch comparison actually run (module n1 vs baseline n2)
    se = s * np.sqrt(1 / n1 + 1 / n2); df = (1 / n1 + 1 / n2) ** 2 / ((1 / n1) ** 2 / (n1 - 1) + (1 / n2) ** 2 / (n2 - 1))
    tc = _st.t.ppf(0.975, df); lo, hi = 0.0, 20 * s
    for _ in range(80):
        m = (lo + hi) / 2; pw = 1 - _st.nct.cdf(tc, df, m / se) + _st.nct.cdf(-tc, df, m / se)
        lo, hi = (lo, m) if (np.isnan(pw) or pw >= 0.8) else (m, hi)
    return hi
nb = R["noise"]["bdd"]["n"]; nd = R["noise"]["detrac"]["n"]
put("MDEActBdd", _mde_unequal(R["noise"]["bdd"]["sd"], 5, nb)); put("MDEActDetrac", _mde_unequal(R["noise"]["detrac"]["sd"], 5, nd))
put("MDEActTenDetrac", _mde_unequal(R["noise"]["detrac"]["sd"], 10, nd))
_r = (R["var_sources"]["var_init"]["sd"] / R["noise"]["bdd"]["sd"]) ** 2; _df = R["var_sources"]["var_init"]["n"] - 1
put("InitShareLo", 100 * _r / _st.f.ppf(0.975, _df, nb - 1), "{:.0f}"); put("InitShareHi", 100 * _r / _st.f.ppf(0.025, _df, nb - 1), "{:.0f}")
put("DataShare", 100 * (R["var_sources"]["var_data"]["sd"] / R["noise"]["bdd"]["sd"]) ** 2, "{:.0f}")
_tr = [r for r in _runs if r["kind"] == "train"]
put("NRunsTotal", len(_runs), "{}"); put("NRunsVviii", sum(r["arm"] == "v8baseline" for r in _tr), "{}")
put("NRunsYoloS", sum(r["arm"].startswith("s") and "yolo11s" in r["model_yaml"] for r in _tr), "{}")
put("NRunsNano", sum(r["arm"] != "v8baseline" and "yolo11s" not in r["model_yaml"] for r in _tr), "{}")
put("NRunsExpl", sum(r["block"].startswith("exploratory") for r in _runs), "{}")
put("GPUHoursTotal", sum(json.load(open(q))["total_seconds"] for q in _g.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))) / 3600, "{:,.0f}")
for name, thr in (("LitBelowNullBdd", R["nullgain"]["bdd"]["all"][0]), ("LitBelowNullDetrac", R["nullgain"]["detrac"]["all"][0]),
                  ("LitBelowSingleDetrac", 1.96 * np.sqrt(2) * R["noise"]["detrac"]["sd"]), ("LitBelowLeak", R["leakage"]["baseline"]["delta"])):
    put(name, 100 * float(np.mean(claims <= thr)), "{:.0f}")
import csv as _csvmod
_rows = list(_csvmod.DictReader(open(ROOT / "results/lit_audit/check_all_120_done.csv")))
put("LitFiveRuns", sum(r["reports_variability"] == "1" and r["n_runs"] == "5" for r in _rows), "{}")
put("LitThreeRuns", sum(r["reports_variability"] == "1" and r["n_runs"] == "3" for r in _rows), "{}")
lb = R["leakage"]["baseline"]["delta"]
put("LeakOverSD", lb / R["noise"]["detrac"]["sd"], "{:.0f}"); put("LeakOverClaim", lb / float(np.median(claims)), "{:.1f}")
# post-reset analyses (session P1); red 'pending' until results/final/post_reset.json exists
PR = json.load(open(ROOT / "results/final/post_reset.json")) if (ROOT / "results/final/post_reset.json").exists() else {}
pend = "\\textcolor{red}{pending}"
def pr(name, path, fmt="{:.2f}"):
    v = PR
    for k in path:
        v = v.get(k) if isinstance(v, dict) else None
    put(name, v if v is not None else pend, fmt)
for ds, k in (("bdd", "Bdd"), ("detrac", "Detrac")):
    pr(f"ReplN{k}", ("replication", ds, "n"), "{}"); pr(f"ReplSD{k}", ("replication", ds, "sd"), "{:.3f}")
    pr(f"ReplRatio{k}", ("replication", ds, "ratio_to_yolo11n"), "{:.1f}"); pr(f"ReplMean{k}", ("replication", ds, "mean"))
for name, path, fmt in (("ScratchMeanBase", ("scratch", "mean_base"), "{:.2f}"), ("ScratchMeanP", ("scratch", "mean_p2"), "{:.2f}"),
                        ("ScratchD", ("scratch", "delta"), "{:+.2f}"), ("ScratchLo", ("scratch", "lo"), "{:+.2f}"), ("ScratchHi", ("scratch", "hi"), "{:+.2f}"),
                        ("ScratchP", ("scratch", "p"), "{:.4f}"), ("ConvMeanBase", ("convergence", "mean_base36"), "{:.2f}"),
                        ("ConvGain", ("convergence", "gain_vs12"), "{:+.2f}"), ("ConvDEma", ("convergence", "ema", "delta36"), "{:+.2f}"),
                        ("ConvLoEma", ("convergence", "ema", "lo"), "{:+.2f}"), ("ConvHiEma", ("convergence", "ema", "hi"), "{:+.2f}"),
                        ("ConvDP", ("convergence", "p2", "delta36"), "{:+.2f}"), ("ConvLoP", ("convergence", "p2", "lo"), "{:+.2f}"),
                        ("ConvHiP", ("convergence", "p2", "hi"), "{:+.2f}"),
                        ("PlaceDCbam", ("placement", "cbam", "backbone", "delta"), "{:+.2f}"), ("PlaceLoCbam", ("placement", "cbam", "backbone", "lo"), "{:+.2f}"),
                        ("PlaceHiCbam", ("placement", "cbam", "backbone", "hi"), "{:+.2f}"), ("PlaceDEma", ("placement", "ema", "backbone", "delta"), "{:+.2f}"),
                        ("PlaceLoEma", ("placement", "ema", "backbone", "lo"), "{:+.2f}"), ("PlaceHiEma", ("placement", "ema", "backbone", "hi"), "{:+.2f}"),
                        ("ScaleMean", ("scale", "mean"), "{:.2f}"), ("ScaleSD", ("scale", "sd"), "{:.3f}"), ("ScaleMDE", ("scale", "mde5"), "{:.2f}"),
                        ("ScaleDEma", ("scale", "ema", "delta"), "{:+.2f}"), ("ScaleLoEma", ("scale", "ema", "lo"), "{:+.2f}"), ("ScaleHiEma", ("scale", "ema", "hi"), "{:+.2f}"),
                        ("ScaleDP", ("scale", "p2", "delta"), "{:+.2f}"), ("ScaleLoP", ("scale", "p2", "lo"), "{:+.2f}"), ("ScaleHiP", ("scale", "p2", "hi"), "{:+.2f}"),
                        ("PowerNEquiv", ("power", "n_equiv"), "{}"), ("PowerNDiff", ("power", "n_diff"), "{}"), ("PowerMDE", ("power", "mde10"), "{:.2f}")):
    pr(name, path, fmt)
put("ScratchRel", PR["scratch"]["rel"] * 100 if "scratch" in PR else pend, "{:+.0f}"); pr("ScaleN", ("scale", "n"), "{}")
NAMES = {"se": "SE", "cbam": "CBAM", "eca": "ECA", "coordatt": "CoordAtt", "simam": "SimAM", "ema": "EMA", "bifpn": "BiFPN", "p2": "the P2 head"}
def join(xs): return "none" if not xs else xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
rows = PR.get("power", {}).get("rows", [])
for verdict, key in (("equivalent", "PowerEquivNames"), ("different", "PowerDiffNames"), ("inconclusive", "PowerInconNames")):
    put(key, join([NAMES[r["arm"]] for r in rows if r["verdict"] == verdict]) if rows else pend, "{}")
p2 = next((r for r in rows if r["arm"] == "p2"), None)
for k, f in (("delta", "PowerDP"), ("lo", "PowerLoP"), ("hi", "PowerHiP")):
    put(f, p2[k] if p2 else pend, "{:+.2f}")
put("PowerMinN", min(r["n"] for r in rows) if rows else pend, "{}")
put("ConvAbsP", -PR["convergence"]["p2"]["delta36"] if "convergence" in PR else pend, "{:.2f}")
put("ScaleAbsP", -PR["scale"]["p2"]["delta"] if "scale" in PR else pend, "{:.2f}")
# review-driven checks: significance cutoffs, EMA sensitivity, variance-source ratio, leakage on identical frames
for ds, k in (("bdd", "Bdd"), ("detrac", "Detrac")):
    put(f"CritFive{k}", _st.t.ppf(0.975, 8) * R["noise"][ds]["sd"] * np.sqrt(2 / 5))
_maps = {}
for q in _g.glob(str(ROOT / "results/a*_s*/runs/*/done.json")):
    j = json.load(open(q)); r = j["row"]
    if r["kind"] == "train" and r["block"] in ("noise_floor", "modules", "fork_parent"):
        _maps.setdefault((r["dataset"], r["arm"]), []).append(100 * j["test_last"]["map"])
put("EmaSDBdd", float(np.std(_maps[("bdd", "ema")], ddof=1)), "{:.3f}")
put("EmaPooledP", float(_st.ttest_ind(_maps[("bdd", "ema")], _maps[("bdd", "baseline")], equal_var=True).pvalue), "{:.2f}")
_vr = (R["var_sources"]["var_data"]["sd"] / R["var_sources"]["var_init"]["sd"]) ** 2
put("VarRatio", _vr, "{:.1f}"); put("VarRatioP", 2 * min(_st.f.sf(_vr, 4, 4), _st.f.cdf(_vr, 4, 4)), "{:.2f}")
put("LitAboveNullBdd", 100 - 100 * float(np.mean(claims <= R["nullgain"]["bdd"]["all"][0])), "{:.0f}")
_LS = ROOT / "results/final/leak_sameframes.json"
_ls = json.load(open(_LS)) if _LS.exists() else None
for key, name in (("baseline", "LeakSameBase"), ("cbam", "LeakSameCbam"), ("p2", "LeakSameP"),
                  ("cbam_effect_shift", "LeakShiftCbam"), ("p2_effect_shift", "LeakShiftP")):
    fm = "{:+.2f}" if "Shift" in name else "{:.2f}"      # inflation of absolute scores unsigned; shifts of module effects signed
    put(name, _ls["estimate"][key] if _ls else pend, fm)
    put(name + "Lo", _ls["ci"][key][0] if _ls else pend, fm); put(name + "Hi", _ls["ci"][key][1] if _ls else pend, fm)
put("LeakSameN", _ls["n_common_frames"] if _ls else pend, "{}"); put("LeakSameSeqs", _ls["n_sequences"] if _ls else pend, "{}")
# UA-DETRAC: seed SD per class and the share of the mAP variance each class carries (covariance decomposition)
_pc = np.array([100 * np.array(json.load(open(q))["test_last"]["per_class_map"]) for q in _g.glob(str(ROOT / "results/a*_s*/runs/*/done.json"))
                if (lambda r: r["dataset"] == "detrac" and r["arm"] == "baseline" and r["kind"] == "train"
                    and r["block"] in ("noise_floor", "modules", "fork_parent"))(json.load(open(q))["row"])])
_m = _pc.mean(1)
for c, nm in enumerate(("Car", "Bus", "Van", "Others")):
    put(f"DetracSD{nm}", float(_pc[:, c].std(ddof=1)))
    put(f"DetracShare{nm}", 100 * float(np.cov(_pc[:, c] / 4, _m)[0, 1] / _m.var(ddof=1)), "{:.0f}")
put("SDDetracNoOthers", float(_pc[:, :3].mean(1).std(ddof=1)), "{:.3f}")
put("LitStatedRuns", sum(r["reports_variability"] == "1" and r["n_runs"].strip().isdigit() for r in _rows), "{}")
for key, name in (("baseline_no_others", "LeakSameBaseNoOthers"), ("baseline_class_others", "LeakSameBaseOthersOnly"),
                  ("baseline_class_car", "LeakSameCar"), ("baseline_class_bus", "LeakSameBus"), ("baseline_class_van", "LeakSameVan")):
    ok = _ls is not None and key in _ls["estimate"]
    put(name, _ls["estimate"][key] if ok else pend, "{:.2f}")
    put(name + "Lo", _ls["ci"][key][0] if ok else pend, "{:.2f}"); put(name + "Hi", _ls["ci"][key][1] if ok else pend, "{:.2f}")
for key, name in (("cbam_effect_shift_no_others", "LeakShiftCbamNoOthers"), ("p2_effect_shift_no_others", "LeakShiftPNoOthers")):
    ok = _ls is not None and key in _ls["estimate"]
    put(name, _ls["estimate"][key] if ok else pend, "{:+.2f}")
    put(name + "Lo", _ls["ci"][key][0] if ok else pend, "{:+.2f}"); put(name + "Hi", _ls["ci"][key][1] if ok else pend, "{:+.2f}")
for ds, k in (("bdd", "Bdd"), ("detrac", "Detrac")):   # the plan states H3 with the median spurious gain
    put(f"NullMedAll{k}", R["nullgain"][ds]["all"][1], "{:+.2f}")
(ROOT / "paper").mkdir(exist_ok=True)
with open(ROOT / "paper/numbers.tex", "w") as f:
    f.write("% generated by analysis/make_numbers.py — do not edit by hand\n")
    for k, v in sorted(M.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(M), "macros written")
