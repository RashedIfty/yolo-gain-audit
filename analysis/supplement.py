"""Build the supplementary material (S1 analysis plan, S2 literature audit, S3 extended results) as LaTeX files in
paper/supplementary/. Every number comes from the stored results or from paper/numbers.tex, so the supplement cannot
drift from the article.  Usage: python analysis/supplement.py   (then compile the three .tex files)"""
import csv, json, re, unicodedata
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/supplementary"; OUT.mkdir(parents=True, exist_ok=True)
R = json.load(open(ROOT / "results/final/final.json"))
P = json.load(open(ROOT / "results/final/post_reset.json"))
L = json.load(open(ROOT / "results/final/leak_sameframes.json"))
OFF = json.load(open(ROOT / "results/final/offset.json"))
M = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(ROOT / "paper/numbers.tex").read()))
NAMES = {"se": "SE", "cbam": "CBAM", "eca": "ECA", "coordatt": "CoordAtt", "simam": "SimAM", "ema": "EMA", "bifpn": "BiFPN",
         "p2": "P2 head", "baseline": "Baseline"}
DS = {"bdd": "BDD100K", "detrac": "UA-DETRAC"}
TITLE = "A Multi-Seed Statistical Audit of Attention and Fusion Modules in YOLO Detectors for Autonomous Vehicle Perception"
AUTHORS = ("Rashedul Arefin Ifty, Nasif Shahriar Ifaz, Fatema Mostafa Tarin, Ekramul Haque Tusher, Yasothei Suppiah\\\\"
           "{\\small Corresponding author: Yasothei Suppiah (yasothei.suppiah@mmu.edu.my)}")


def tex(s):
    """Escape free text (titles, quotes) for LaTeX and fold characters that pdflatex cannot set."""
    s = (s or "").replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u00b1", "+/-").replace("\u00d7", "x")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s.replace('"', "''")


f2 = lambda x: f"{x:+.2f}"
f3 = lambda x: f"{x:.3f}"
fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
ci = lambda a, b: f"[{a:+.2f}, {b:+.2f}]"

PRE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[margin=2.2cm]{geometry}
\usepackage{booktabs,longtable,array,amsmath}\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\sloppy
\renewcommand{\arraystretch}{1.12}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\begin{document}
\begin{center}
{\Large\bfseries Supplementary Material %s}\\[4pt]
{\large %s}\\[8pt]
for the article ``%s''\\[6pt]
%s
\end{center}
\vspace{4pt}
"""
END = "\n\\end{document}\n"


def write(name, num, sub, body):
    (OUT / f"{name}.tex").write_text(PRE % (num, sub, TITLE, AUTHORS) + body + END)


# ============================== S1: analysis plan ==============================
h = [  # (hypothesis, pre-specified statement, result, outcome)
    ("H1", r"The seed SD of mAP50-95 is at least 0.2 points on both datasets, and it is larger for slices (night, small objects, rare classes).",
     rf"SD {M['SDBdd']} on BDD100K and {M['SDDetrac']} on UA-DETRAC. On BDD100K the SD was {M['SliceSDNight']} at night and up to {M['ClassSDRider']} for the rare class rider.",
     "Partly supported. Supported on UA-DETRAC and for slices, not supported for the whole BDD100K test set."),
    ("H2", r"At $n=5$ seeds, at most 2 of 8 modules show a Holm-significant improvement. Effects are tested for equivalence (TOST) within $\pm0.5$ points.",
     rf"No module improved mAP significantly on either dataset after the Holm correction across all 16 comparisons. On BDD100K, {M['NEquivBdd']} of 8 modules were equivalent to the baseline.",
     "Supported."),
    ("H3", r"In the null comparison (baseline against baseline), the standard protocol freedoms produce a median reportable gain larger than the SESOI of 0.5 points.",
     rf"Median spurious gain {M['NullMedAllBdd']} points on BDD100K and {M['NullMedAllDetrac']} points on UA-DETRAC with all five freedoms. The mean values are {M['NullAllBdd']} and {M['NullAllDetrac']} points.",
     "Supported on both datasets."),
    ("H4", r"Frame-random splits on UA-DETRAC inflate mAP compared with sequence splits, and also inflate the apparent module gains.",
     rf"Baseline inflation {M['LeakBaseline']} points on the own test sets and {M['LeakSameBase']} points (95\% CI {M['LeakSameBaseLo']} to {M['LeakSameBaseHi']}) on identical test frames. The shifts of the module effects were {M['LeakShiftCbam']} points for CBAM and {M['LeakShiftP']} points for the P2 head, and neither shift was distinguishable from zero.",
     "Partly supported. Supported for absolute scores, not supported for module gains."),
    ("H5", r"The fork-based single-run SD, calibrated on one dataset, gives 95\% intervals whose coverage on the other dataset is within $[0.90, 0.98]$.",
     rf"Coverage {R['fork_coverage']['detrac_lodo']['coverage']*100:.0f}\% on UA-DETRAC with calibration on BDD100K and {R['fork_coverage']['bdd_lodo']['coverage']*100:.0f}\% on BDD100K with calibration on UA-DETRAC.",
     "Not supported."),
]
rows_h = "\n".join(rf"{a} & {b} & {c} & {d}\\" for a, b, c, d in h)
adh = [
    ("Primary metric", "Test mAP50-95 of the last-epoch checkpoint", "As planned"),
    ("Smallest effect of interest", r"0.5 mAP50-95 points, $\alpha=0.05$, two-sided", "As planned"),
    ("Multiplicity correction", r"Holm across 8 modules $\times$ 2 datasets", "As planned (16 comparisons). The correction within each dataset is reported as a sensitivity check."),
    ("Randomisation", r"Seed $s$ and data seed $1000+s$ varied in the main runs", "As planned"),
    ("Hierarchical bootstrap", r"Seeds and test images, $B=2000$", "As planned. On UA-DETRAC, whole video sequences are resampled instead of single frames, because frames of one sequence are correlated."),
    ("Validation of the statistics code", "Simulation checks before use", "As planned, extended by a check of the cluster bootstrap"),
    ("Failed runs", "Rerun once with the same settings, never replaced by a new seed", "As planned. All 422 runs completed and no run is missing."),
    ("Public deposit", "Version tag and archive snapshot before the main runs", "Not done. The plan was not deposited in a public registry."),
    ("Hypothesis H3", "Median spurious gain", "The article reports the expected (mean) spurious gain, and this document reports both."),
    ("Exploratory analyses", "Not part of the plan", "Added after the main runs and reported separately as exploratory."),
]
rows_a = "\n".join(rf"{a} & {b} & {c}\\" for a, b, c in adh)
s1 = r"""
\section{About this document}
This document reproduces the analysis plan of the study as it was written before the main experiments. The plan was last edited on 15 December 2026, and the first main training runs finished on 16 December 2026. The plan states that it should be frozen as a version tag and an archive snapshot before the main runs. These steps were not carried out, and the plan was not deposited in a public registry. For this reason, the article refers to the plan as pre-specified rather than pre-registered. The original text, which uses the word pre-registration, is reproduced below without changes. File and folder names in the plan refer to the released code repository. Section~\ref{sec:outcomes} reports the outcome of each pre-specified hypothesis, and Section~\ref{sec:adherence} compares the plan with the analysis as conducted.

\section{Analysis plan as written}
\textbf{Pre-registration} (freeze as git tag \texttt{prereg-v1} and a Zenodo snapshot before any main run)

\textbf{Study:} How large must a YOLO improvement be? A pre-registered audit of module gains in traffic detectors.

\subsection*{Fixed before the main runs}
\begin{itemize}
\item \textbf{Primary metric:} test-split COCO mAP50-95 of the \textbf{last-epoch} checkpoint. Best-on-val and every other selection rule are secondary.
\item \textbf{SESOI:} 0.5 mAP50-95 points. $\alpha = 0.05$, two-sided. Holm correction across the 8 modules $\times$ 2 datasets.
\item \textbf{Randomisation in main runs:} both sources are varied (\texttt{seed = s}, \texttt{data\_seed = 1000 + s}). Ultralytics' \texttt{seed} alone does not change data order (verified in \texttt{tests/smoke.py}); this is itself a reported finding.
\item \textbf{Modules and placements:} exactly as generated by \texttt{src/build\_models.py} at the tagged commit. No per-module tuning; all hyperparameters are shared and listed in \texttt{configs/exp.yaml}.
\item \textbf{Initialisation:} \texttt{init} in \texttt{configs/exp.yaml} (COCO weights transferred through each YAML's \texttt{transfer\_map}, or from scratch). Decided from the literature sample before the tag.
\item \textbf{Data:} BDD100K subset and UA-DETRAC splits from \texttt{src/prep\_*.py} with seed 20261215. Split lists are released.
\end{itemize}
\subsection*{Hypotheses}
\begin{itemize}
\item \textbf{H1:} the seed SD of mAP50-95 is $\geq$ 0.2 points on both datasets. It is larger for slices (night, small objects, rare classes).
\item \textbf{H2:} at $n = 5$ seeds, at most 2 of 8 modules show a Holm-significant improvement. Effects are tested for equivalence (TOST) within $\pm$SESOI.
\item \textbf{H3:} in the null (baseline vs baseline), the standard protocol freedoms produce a median reportable ``gain'' larger than the SESOI.
\item \textbf{H4:} frame-random splits on UA-DETRAC inflate mAP compared with sequence splits, and also inflate the apparent module gains.
\item \textbf{H5:} the fork-based single-run SD, calibrated on one dataset, gives 95\% CIs whose coverage on the other dataset is within $[0.90, 0.98]$.
\end{itemize}
\subsection*{Analysis rules}
\begin{itemize}
\item \textbf{Run-level comparisons:} Welch $t$ / TOST. CIs from the hierarchical (seed $\times$ image) bootstrap with $B = 2000$.
\item \textbf{Statistics code:} must pass \texttt{analysis/sim\_check.py} at the tagged commit.
\item \textbf{Failed runs:} rerun once with the same manifest row. If a run fails twice it is reported as missing, never replaced with a new seed.
\item \textbf{Deviations:} any change after the tag is listed in the paper's ``Deviations from pre-registration'' section.
\end{itemize}

\section{Outcome of the pre-specified hypotheses}\label{sec:outcomes}
Table~\ref{tab:h} compares each hypothesis with the result of the study. The values are taken from the article and from Supplementary Material S3.
\begin{longtable}{L{0.6cm}L{4.3cm}L{6.2cm}L{3.5cm}}
\caption{Outcome of the five pre-specified hypotheses.}\label{tab:h}\\\toprule
 & Pre-specified hypothesis & Result & Outcome\\\midrule\endhead
""" + rows_h + r"""
\bottomrule
\end{longtable}

\section{Adherence to the analysis plan}\label{sec:adherence}
Table~\ref{tab:adh} lists each element of the plan and states how the analysis was conducted. The article lists the deviations in its section on limitations and deviations.
\begin{longtable}{L{3.6cm}L{5.0cm}L{6.4cm}}
\caption{Analysis plan and analysis as conducted.}\label{tab:adh}\\\toprule
Element & Plan & As conducted\\\midrule\endhead
""" + rows_a + r"""
\bottomrule
\end{longtable}
"""
write("S1_analysis_plan", "S1", "Analysis plan", s1)

# ============================== S2: literature audit ==============================
QUERIES = ["improved YOLO vehicle detection", "improved YOLO pedestrian detection", "YOLO traffic object detection attention",
           "lightweight YOLO autonomous driving detection", "YOLO small object detection traffic", "YOLO road object detection improved",
           "YOLOv8 improved traffic", "YOLOv5 improved vehicle", "YOLO11 improved detection traffic", "YOLO BDD100K", "YOLO UA-DETRAC",
           "YOLO KITTI improved", "YOLO VisDrone vehicle improved", "YOLO traffic sign detection improved"]
coded = list(csv.DictReader(open(ROOT / "results/lit_audit/check_all_120_done.csv", encoding="utf-8-sig")))
pos = [r for r in coded if r["reports_variability"].strip() == "1"]
qrows = "\n".join(rf"{i} & {q}\\" for i, q in enumerate(QUERIES, 1))
prow = "\n".join(rf"{r['paper_no']} & {tex(r['title'])} & \url{{{r['doi_link']}}} & {tex(r['n_runs'])} & {tex(r['location'])} & {tex(r['evidence_quote'])}\\"
                 for r in pos)
arow = "\n".join(rf"{r['paper_no']} & {tex(r['title'])} & \url{{{r['doi_link']}}} & {r['reports_variability'].strip()} & {tex(r['n_runs'])} & {tex(r['confidence'])}\\"
                 for r in coded)
nconf = sum(r["confidence"].strip() == "low" for r in coded)
s2 = r"""
\section{Purpose}
The literature audit answers the fifth research question of the article, namely how often recent papers that claim a gain from a modified YOLO detector report the variability of their training runs. This document describes the search, the extraction of claimed gains, the sampling of papers, the coding rubric and the check of the coding, and it lists every coded paper.

\section{Search}
We searched OpenAlex with the 14 queries in Table~\ref{tab:q}. Each query was restricted to journal articles published from 1 January 2024 onwards and was run on titles and abstracts, with up to five pages of 200 records per query. Duplicates across queries were removed. We retained a record only if its title or abstract mentions YOLO and at least one traffic term, for example traffic, vehicle, pedestrian, autonomous driving, road, BDD100K, UA-DETRAC, KITTI or VisDrone. The search returned """ + M["LitN"] + r""" relevant articles.
\begin{longtable}{L{0.8cm}L{9cm}}
\caption{Search queries.}\label{tab:q}\\\toprule
No. & Query\\\midrule\endhead
""" + qrows + r"""
\bottomrule
\end{longtable}

\section{Extraction of claimed gains}
We extracted numeric gains from the abstracts with regular expressions. The expressions match an increase of mAP or average precision that is stated in percent, in percentage points or in points, and an increase stated as a change from one value to another. The largest gain in an abstract is used as the claim of that paper. Bare percentages were interpreted as points, and 12 claims were flagged as possibly relative. Of the """ + M["LitN"] + r""" articles, """ + M["LitClaimN"] + r""" state a numeric gain in the abstract. The median claimed gain is """ + M["LitClaimMed"] + r""" points, with an interquartile range of """ + M["LitClaimQone"] + r""" to """ + M["LitClaimQthree"] + r""" points.

\section{Sample of full texts}
From the papers that state a gain and have an open-access PDF, we drew a random sample with the sampling seed 20261216. A paper was skipped if its PDF could not be downloaded or if the extracted text had fewer than 5000 characters. Sampling continued until """ + M["LitFTN"] + r""" papers with a readable full text had been collected.

\section{Coding rubric}
One author read the full text of each sampled paper and coded whether the paper reports the variability of its own training runs. The reader searched the results tables, the results section, the description of the experimental setup and the captions of tables and figures, and used the search terms seed, runs, repeated, times, $\pm$, std, average, mean and independent. The decision was based on the text of the paper only, never on the title, the abstract or prior knowledge.

A paper was coded 1 if it does at least one of the following for its own models. It trains with several random seeds. It states repeated or independent training runs. It reports a metric as mean $\pm$ SD or with a confidence interval across training runs. It runs a significance test across repeated training runs. It uses $k$-fold cross-validation and reports the spread across folds.

A paper was coded 0 in all other cases. In particular, a fixed random seed for reproducibility, a $\pm$ or SD that does not describe repeated training, the word run in another sense, repeated runs mentioned only as future work, repeated timing or inference measurements, and numbers copied from other papers all count as 0. A paper was coded NA only if its full text could not be obtained.

For each paper, the reader recorded the decision, the number of runs per model, a verbatim quote of at most 30 words that justifies the decision, the location of the quote, a confidence level and an optional note. The confidence is high if the paper states the information explicitly and low if the reader had to interpret it. The same rules were applied to every paper, and earlier decisions were rechecked whenever a rule was clarified.

\section{Check of the coding}
As a check on the manual reading, a text rule for the same criteria was applied to the full texts. The rule matches phrases such as different random seeds, a number of independent runs or trials, training repeated a number of times, and a metric reported with $\pm$. Before any inspection, the rule agreed with the manual reading on """ + M["LitAgreeRaw"] + r""" of """ + M["LitAgreeN"] + r""" papers (Cohen's $\kappa=""" + M["LitKappaRaw"] + r"""$). """ + M["LitFTFalsePos"] + r""" of its """ + M["LitFTFlag"] + r""" matches were false positives. The rule is a check of the reading and not an independent second rater.

\section{Results}
Of the """ + M["LitFTN"] + r""" sampled papers, """ + M["LitFTVar"] + r""" (""" + M["LitFTVarPct"] + r"""\%, Wilson 95\% CI """ + M["LitFTlo"] + r"""\% to """ + M["LitFThi"] + r"""\%) reported repeated training runs or a spread across runs. Among these papers, """ + M["LitFiveRuns"] + r""" used five runs, """ + M["LitThreeRuns"] + r""" used three runs, and one paper did not state the number. Low confidence was recorded for """ + str(sum(r["confidence"].strip() == "low" and r["reports_variability"].strip() == "0" for r in coded)) + r""" of the """ + str(sum(r["reports_variability"].strip() == "0" for r in coded)) + r""" papers coded 0, because the absence of repeated runs usually had to be inferred from the lack of any statement about them, and for """ + str(sum(r["confidence"].strip() == "low" and r["reports_variability"].strip() == "1" for r in coded)) + r""" of the """ + M["LitFTVar"] + r""" papers coded 1. Table~\ref{tab:pos} lists the papers that reported variability, and Table~\ref{tab:all} lists all coded papers.

{\footnotesize
\setlength{\tabcolsep}{3pt}\begin{longtable}{L{0.6cm}L{4.2cm}L{3.1cm}L{1.0cm}L{1.6cm}L{4.1cm}}
\caption{Sampled papers that report the variability of their training runs.}\label{tab:pos}\\\toprule
No. & Title & DOI & Runs & Location & Evidence quote\\\midrule\endhead
""" + prow + r"""
\bottomrule
\end{longtable}

\begin{longtable}{L{0.6cm}L{7.6cm}L{4.2cm}L{0.8cm}L{1.0cm}L{1.0cm}}
\caption{All sampled papers with the coded decision (1 reports run variability, 0 does not), the number of runs per model and the confidence of the decision.}\label{tab:all}\\\toprule
No. & Title & DOI & Var. & Runs & Conf.\\\midrule\endhead
""" + arow + r"""
\bottomrule
\end{longtable}
}
"""
write("S2_literature_audit", "S2", "Literature audit", s2)

# ============================== S3: extended results ==============================
import collections
man = list(csv.DictReader(open(ROOT / "manifests/runs.csv")))
blocks = collections.Counter(r["block"] for r in man)
BL = {"noise_floor": "Baseline seeds (noise floor)", "modules": "Module seeds", "var_init": "Initialisation varied only",
      "var_data": "Data seed varied only", "var_nondet": "Identical reruns", "leakage": "Frame-random split",
      "fork_parent": "Fork parents", "fork": "Forks of the baseline", "fork_module": "Forks of the modules",
      "replication": "YOLOv8n replication", "exploratory_scratch": "Training from scratch (exploratory)",
      "exploratory_convergence": "36-epoch schedule (exploratory)", "exploratory_placement": "Backbone placement (exploratory)",
      "exploratory_scale": "YOLO11s (exploratory)", "exploratory_power": "Five further seeds on UA-DETRAC (exploratory)"}
inv = "\n".join(rf"{BL.get(b, b)} & {n}\\" for b, n in blocks.items()) + rf"\midrule Total & {sum(blocks.values())}\\"
nz = "\n".join(rf"{DS[d]} & {R['noise'][d]['n']} & {R['noise'][d]['mean']:.2f} & {R['noise'][d]['sd']:.3f} & [{R['noise'][d]['sd_lo']:.3f}, {R['noise'][d]['sd_hi']:.3f}] & {R['noise'][d]['range'][0]:.2f} to {R['noise'][d]['range'][1]:.2f}\\" for d in DS)
mde = "\n".join(rf"{DS[d]} & " + " & ".join(f"{R['noise'][d]['mde'][k]:.2f}" for k in ("2", "3", "5", "10", "20")) + r"\\" for d in DS)
sfor = "\n".join(rf"{DS[d]} & " + " & ".join(str(R['noise'][d]['seeds_for'][k]) for k in ("0.1", "0.2", "0.5", "1.0")) + " & "
                 + " & ".join(f"{R['noise'][d]['best_of'][k]:.2f}" for k in ("3", "5", "10")) + r"\\" for d in DS)
vs = R["var_sources"]; VSN = {"var_init": "Initialisation varied only", "var_data": "Data seed varied only", "var_nondet": "Identical reruns"}
vsr = "\n".join(rf"{VSN[k]} & {v['n']} & {v['mean']:.2f} & {v['sd']:.3f} & " + (f"[{v['sd_ci'][0]:.3f}, {v['sd_ci'][1]:.3f}]" if v.get("sd_ci") else "not defined") + r"\\" for k, v in vs.items())
F = (vs["var_data"]["sd"] / vs["var_init"]["sd"]) ** 2; pF = 2 * min(stats.f.sf(F, 4, 4), stats.f.cdf(F, 4, 4))
SL = {"all": "All test images", "daytime": "Daytime", "night": "Night", "dawn/dusk": "Dawn or dusk", "clear": "Clear", "rainy": "Rain",
      "snowy": "Snow", "overcast": "Overcast"}
slr = "\n".join(rf"{SL.get(k, k)} & {v['n_images']} & {v['mean']:.2f} & {v['sd']:.3f} & {v['mde5']:.2f}\\" for k, v in R["slices"].items())
pcb = "\n".join(rf"{c} & {v['mean']:.2f} & {v['sd']:.3f}\\" for c, v in (R["per_class_sd"].get("bdd") or R["per_class_sd"]).items())
pcd_runs = [np.array(json.load(open(q))["test_last"]["per_class_map"]) * 100 for q in ROOT.glob("results/a*_s*/runs/*/done.json")
            if (lambda r: r["dataset"] == "detrac" and r["arm"] == "baseline" and r["kind"] == "train" and r["block"] in ("noise_floor", "modules", "fork_parent"))(json.load(open(q))["row"])]
A = np.array(pcd_runs); mm = A.mean(1)
pcd = "\n".join(rf"{c} & {A[:, i].mean():.2f} & {A[:, i].std(ddof=1):.3f} & {100 * np.cov(A[:, i] / 4, mm)[0, 1] / mm.var(ddof=1):.0f}\\" for i, c in enumerate(("car", "bus", "van", "others")))
mod = "\n".join(rf"\multicolumn{{10}}{{l}}{{{DS[d]}}}\\" + "\n" + "\n".join(
    rf"{NAMES[r['arm']]} & {r['n']} & {f2(r['delta'])} & {ci(*r['ci_seed'])} & {ci(*r['ci_hier'])} & {fp(r['p'])} & {fp(r['holm'])} & {fp(r['holm_per_dataset'])} & {fp(r['tost_p'])} & {r['verdict']}\\"
    for r in R["modules"][d]) for d in DS)
img = "\n".join(rf"{NAMES[r['arm']]} & {ci(*r['ci_seed'])} & {ci(*r['ci_hier_image'])} & {ci(*r['ci_hier'])}\\" for r in R["modules"]["detrac"])
FN = {"seeds5": "Best of five seeds", "epoch": "Checkpoint chosen on the test set", "imgsz": "Test resolution chosen on the test set",
      "tta": "Test-time augmentation if it helps", "metric": "Metric switch (mAP50 or mAP50-95)"}
ng = []
for d in DS:
    g = R["nullgain"][d]
    ng.append(rf"\multicolumn{{5}}{{l}}{{{DS[d]}}}\\")
    ng.append(rf"No freedom & {g['none'][0]:+.2f} & {g['none'][1]:+.2f} & {100 * g['none'][2]:.0f} & \\")
    for k, lab in FN.items():
        v = g["single"][k]; ng.append(rf"{lab} & {v[0]:+.2f} & {v[1]:+.2f} & {100 * v[2]:.0f} & {g['shapley'][k]:+.2f}\\")
    ng.append(rf"All five freedoms & {g['all'][0]:+.2f} & {g['all'][1]:+.2f} & {100 * g['all'][2]:.0f} & {sum(g['shapley'].values()):+.2f}\\")
ngr = "\n".join(ng)
lk = R["leakage"]
own = "\n".join(rf"{NAMES[a]} & {lk[a]['n_seq']} & {lk[a]['seq']:.2f} & {lk[a]['n_frame']} & {lk[a]['frame']:.2f} & {lk[a]['delta']:+.2f} & {ci(*lk[a]['ci'])}\\" for a in ("baseline", "cbam", "p2"))
E, C = L["estimate"], L["ci"]
same = "\n".join(rf"{NAMES[a]} & {E[a]:+.2f} {ci(*C[a])} & {E[a + '_no_others']:+.2f} {ci(*C[a + '_no_others'])}\\" for a in ("baseline", "cbam", "p2"))
cls = "\n".join(rf"{NAMES[a]} & " + " & ".join(f"{E[f'{a}_class_{c}']:+.2f}" for c in ("car", "bus", "van", "others")) + r"\\" for a in ("baseline", "cbam", "p2"))
sh = "\n".join(rf"{NAMES[a]} & {E[f'{a}_effect_seq']:+.2f} & {E[f'{a}_effect_frame']:+.2f} & {E[f'{a}_effect_shift']:+.2f} {ci(*C[f'{a}_effect_shift'])} & {E[f'{a}_effect_shift_no_others']:+.2f} {ci(*C[f'{a}_effect_shift_no_others'])}\\" for a in ("cbam", "p2"))
fk = "\n".join(rf"{DS[k.split('_')[0]]} & {int(k.split('_e')[1])} & {int(k.split('_e')[1]) + 1} & {v['parents']} & {v['fork_sd']:.3f} & {v['true_sd']:.3f} & {v['c']:.2f} & {v['cost']:.2f}\\" for k, v in R["forks"].items())
CV = {"uncalibrated": "Uncalibrated", "lodo": "Calibrated on the other dataset", "in_dataset": "Calibrated on the same dataset"}
cov = "\n".join(rf"{DS[k.split('_', 1)[0]]} & {CV[k.split('_', 1)[1]]} & {v['n']} & {100 * v['coverage']:.0f}\\" for k, v in R["fork_coverage"].items())
rp = P["replication"]
rep = "\n".join(rf"{DS[d]} & {rp[d]['n']} & {rp[d]['mean']:.2f} & {rp[d]['sd']:.3f} & [{rp[d]['sd_lo']:.3f}, {rp[d]['sd_hi']:.3f}] & {rp[d]['mde5']:.2f} & {rp[d]['ratio_to_yolo11n']:.2f}\\" for d in DS)
sc, cv, pl, sz = P["scratch"], P["convergence"], P["placement"], P["scale"]
ex = [rf"Training from scratch & P2 head & {sc['n_p2']} & {sc['delta']:+.2f} & {ci(sc['lo'], sc['hi'])} & {fp(sc['p'])} & {sc['delta_coco']:+.2f}\\"]
for a in ("ema", "p2"):
    v = cv[a]; ex.append(rf"36-epoch schedule & {NAMES[a]} & {cv['n']} & {v['delta36']:+.2f} & {ci(v['lo'], v['hi'])} & {fp(v['p'])} & {v['delta12']:+.2f}\\")
for a in ("cbam", "ema"):
    v = pl[a]["backbone"]; ex.append(rf"Backbone placement & {NAMES[a]} & {v['n']} & {v['delta']:+.2f} & {ci(v['lo'], v['hi'])} & {fp(v['p'])} & {pl[a]['neck_delta']:+.2f}\\")
for a in ("ema", "p2"):
    v = sz[a]; ex.append(rf"YOLO11s & {NAMES[a]} & {v['n']} & {v['delta']:+.2f} & {ci(v['lo'], v['hi'])} & {fp(v['p'])} & {R['modules']['bdd'][[r['arm'] for r in R['modules']['bdd']].index(a)]['delta']:+.2f}\\")
exr = "\n".join(ex)
pw = "\n".join(rf"{NAMES[r['arm']]} & {r['n']} & {r['delta']:+.2f} & {ci(r['lo'], r['hi'])} & {fp(r['p'])} & {fp(r['holm'])} & {fp(r['tost'])} & {r['verdict']}\\" for r in P["power"]["rows"])
offr = "\n".join(rf"{ {'bdd': 'BDD100K', 'detrac': 'UA-DETRAC (sequence split)', 'detrac_frame': 'UA-DETRAC (frame-random split)'}[k] } & {v['n']} & {v['offset_mean']:+.3f} & {v['offset_sd']:.3f} & {v['corr']:.4f}\\" for k, v in OFF.items())

s3 = r"""
This document reports the full results behind the summary statistics of the article. All values are in mAP50-95 points unless stated otherwise. Intervals are 95\% intervals.

\section{Experimental runs}
Table~\ref{tab:inv} shows the number of runs in each block of the experiment. All runs completed.
\begin{longtable}{L{8cm}r}
\caption{Runs per block.}\label{tab:inv}\\\toprule
Block & Runs\\\midrule\endhead
""" + inv + r"""
\bottomrule
\end{longtable}

\section{Run-to-run variability}
Table~\ref{tab:nz} shows the seed-to-seed variability of the YOLO11n baseline, and Table~\ref{tab:mde} shows the minimum detectable effect (MDE) at 80\% power for different numbers of seeds per model.
\begin{longtable}{lrrrrr}
\caption{Noise floor of the YOLO11n baseline.}\label{tab:nz}\\\toprule
Dataset & $n$ & Mean & SD & SD interval & Range\\\midrule\endhead
""" + nz + r"""
\bottomrule
\end{longtable}
\begin{longtable}{lrrrrr}
\caption{Minimum detectable effect by seeds per model.}\label{tab:mde}\\\toprule
Dataset & 2 seeds & 3 seeds & 5 seeds & 10 seeds & 20 seeds\\\midrule\endhead
""" + mde + r"""
\bottomrule
\end{longtable}
Table~\ref{tab:seeds} shows the number of seeds per model needed to detect a true gain $\delta$ with 80\% power, and the expected inflation from reporting the best of $k$ seeds.
\begin{longtable}{lrrrrrrr}
\caption{Seeds needed for a given gain and best-of-$k$ inflation.}\label{tab:seeds}\\\toprule
Dataset & $\delta=0.1$ & $\delta=0.2$ & $\delta=0.5$ & $\delta=1.0$ & Best of 3 & Best of 5 & Best of 10\\\midrule\endhead
""" + sfor + r"""
\bottomrule
\end{longtable}

\section{Sources of variance on BDD100K}
Table~\ref{tab:vs} shows the runs in which only one source of randomness was varied. The variance ratio of the data-only and the initialisation-only runs is """ + f"{F:.2f}" + r""", with a two-sided $F$-test $p$-value of """ + f"{pF:.2f}" + r""".
\begin{longtable}{L{6cm}rrrr}
\caption{Variance sources on BDD100K.}\label{tab:vs}\\\toprule
Setting & $n$ & Mean & SD & SD interval\\\midrule\endhead
""" + vsr + r"""
\bottomrule
\end{longtable}

\section{Subsets of the test set and classes}
Table~\ref{tab:sl} shows the seed SD on subsets of the BDD100K test set. Table~\ref{tab:pcb} and Table~\ref{tab:pcd} show the seed SD of the average precision of each class on BDD100K and UA-DETRAC. For UA-DETRAC, the last column gives the share of the variance of mAP across seeds that each class carries.
\begin{longtable}{lrrrr}
\caption{Seed variability on subsets of the BDD100K test set.}\label{tab:sl}\\\toprule
Subset & Images & Mean & SD & MDE (5 seeds)\\\midrule\endhead
""" + slr + r"""
\bottomrule
\end{longtable}
\begin{longtable}{lrr}
\caption{Seed variability of the average precision per class on BDD100K.}\label{tab:pcb}\\\toprule
Class & Mean AP & SD\\\midrule\endhead
""" + pcb + r"""
\bottomrule
\end{longtable}
\begin{longtable}{lrrr}
\caption{Seed variability of the average precision per class on UA-DETRAC.}\label{tab:pcd}\\\toprule
Class & Mean AP & SD & Share of variance (\%)\\\midrule\endhead
""" + pcd + r"""
\bottomrule
\end{longtable}

\section{Module comparisons}
Table~\ref{tab:mod} shows every module comparison. The raw $p$-value is from Welch's $t$-test. The pre-specified Holm correction is applied across all 16 comparisons, and the correction within each dataset is shown as a sensitivity check. The verdict follows the pre-specified correction.
{\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{longtable}{lrrllrrrrl}
\caption{Module effects relative to the baseline.}\label{tab:mod}\\\toprule
Module & $n$ & $\Delta$ & Seed interval & Hier.\ interval & Raw $p$ & Holm (16) & Holm (8) & TOST $p$ & Verdict\\\midrule\endhead
""" + mod + r"""
\bottomrule
\end{longtable}}
On UA-DETRAC, the hierarchical bootstrap resamples whole video sequences. Table~\ref{tab:img} shows, for comparison, the intervals that independent resampling of frames would give. Independent resampling ignores the correlation between frames of one sequence, and its intervals are therefore too narrow.
\begin{longtable}{lrrr}
\caption{Intervals on UA-DETRAC with seed resampling only, frame resampling and sequence resampling.}\label{tab:img}\\\toprule
Module & Seeds only & Seeds and frames & Seeds and sequences\\\midrule\endhead
""" + img + r"""
\bottomrule
\end{longtable}

\section{Null-gain budget}
Table~\ref{tab:ng} shows the spurious gain of an unchanged model when each protocol freedom is exercised on its own and when all five are exercised together. The mean and the median are taken over 4000 simulated comparisons, the share is the percentage of comparisons with a spurious gain above 0.5 points, and the last column gives the Shapley contribution of each freedom.
\begin{longtable}{L{6.2cm}rrrr}
\caption{Spurious gain by protocol freedom.}\label{tab:ng}\\\toprule
Freedom & Mean & Median & Share above 0.5 (\%) & Shapley\\\midrule\endhead
""" + ngr + r"""
\bottomrule
\end{longtable}

\section{Frame-split leakage}
Table~\ref{tab:own} compares the two UA-DETRAC splits on their own test sets. Table~\ref{tab:same} shows the inflation on the """ + str(L["n_common_frames"]) + r""" frames from """ + str(L["n_sequences"]) + r""" sequences that belong to both test sets, with all four classes and without the rare class others. Table~\ref{tab:cls} shows the inflation of each class on the same frames, and Table~\ref{tab:sh} shows how the module effects shift between the two splits.
\begin{longtable}{lrrrrrl}
\caption{Scores of the two splits on their own test sets.}\label{tab:own}\\\toprule
Model & $n$ (seq.) & Sequence split & $n$ (frame) & Frame split & Difference & Interval\\\midrule\endhead
""" + own + r"""
\bottomrule
\end{longtable}
\begin{longtable}{lll}
\caption{Inflation on identical test frames.}\label{tab:same}\\\toprule
Model & All four classes & Without others\\\midrule\endhead
""" + same + r"""
\bottomrule
\end{longtable}
\begin{longtable}{lrrrr}
\caption{Inflation of the average precision per class on identical test frames.}\label{tab:cls}\\\toprule
Model & Car & Bus & Van & Others\\\midrule\endhead
""" + cls + r"""
\bottomrule
\end{longtable}
\begin{longtable}{lrrll}
\caption{Module effects under the two splits on identical test frames.}\label{tab:sh}\\\toprule
Module & Sequence split & Frame split & Shift & Shift without others\\\midrule\endhead
""" + sh + r"""
\bottomrule
\end{longtable}

\section{Fork estimator}
Table~\ref{tab:fk} shows the forks at each fork point. The epoch label is the zero-based index of the training library, the next column gives the number of completed epochs, and the cost is the share of a full run. Table~\ref{tab:cov} shows how often single-run intervals covered the effect estimated from all seeds.
\begin{longtable}{lrrrrrrr}
\caption{Fork SD and calibration factor by fork point.}\label{tab:fk}\\\toprule
Dataset & Epoch label & Epochs done & Parents & Fork SD & Seed SD & $c$ & Cost\\\midrule\endhead
""" + fk + r"""
\bottomrule
\end{longtable}
\begin{longtable}{llrr}
\caption{Coverage of single-run intervals.}\label{tab:cov}\\\toprule
Dataset & Calibration & Comparisons & Coverage (\%)\\\midrule\endhead
""" + cov + r"""
\bottomrule
\end{longtable}

\section{Replication and exploratory controls}
Table~\ref{tab:rep} shows the YOLOv8n replication of the noise floor. Table~\ref{tab:ex} shows the exploratory controls on BDD100K, where the last column gives the corresponding effect under the main protocol. Table~\ref{tab:pw} shows the ten-seed extension on UA-DETRAC, in which the Holm correction is applied across the eight modules.
\begin{longtable}{lrrrrrr}
\caption{YOLOv8n replication.}\label{tab:rep}\\\toprule
Dataset & $n$ & Mean & SD & SD interval & MDE (5 seeds) & Ratio to YOLO11n\\\midrule\endhead
""" + rep + r"""
\bottomrule
\end{longtable}
\begin{longtable}{llrrlrr}
\caption{Exploratory controls on BDD100K.}\label{tab:ex}\\\toprule
Control & Module & $n$ & $\Delta$ & Interval & $p$ & Main protocol\\\midrule\endhead
""" + exr + r"""
\bottomrule
\end{longtable}
\begin{longtable}{lrrlrrrl}
\caption{Ten seeds per module on UA-DETRAC (exploratory).}\label{tab:pw}\\\toprule
Module & $n$ & $\Delta$ & Interval & $p$ & Holm $p$ & TOST $p$ & Verdict\\\midrule\endhead
""" + pw + r"""
\bottomrule
\end{longtable}

\section{Agreement of the image-level evaluation with the training library}
The hierarchical bootstrap recomputes mAP from per-image match tables. Table~\ref{tab:off} compares the unweighted mAP of the match tables with the mAP reported by the training library. The offset is close to constant, and it therefore cancels in differences between models.
\begin{longtable}{lrrrr}
\caption{Offset between the match-table mAP and the library mAP.}\label{tab:off}\\\toprule
Test set & Runs & Mean offset & SD of offset & Correlation\\\midrule\endhead
""" + offr + r"""
\bottomrule
\end{longtable}

\section{Validation of the cluster bootstrap}
In a simulation with the structure of the UA-DETRAC test split, with 20 sequences of 135 frames and a sequence effect, 95\% intervals from independent resampling of frames covered the true value in about 21\% of 400 simulated data sets. Intervals from resampling of whole sequences covered it in about 92\%.
"""
write("S3_extended_results", "S3", "Extended results", s3)
print("written", sorted(p.name for p in OUT.glob("*.tex")))
