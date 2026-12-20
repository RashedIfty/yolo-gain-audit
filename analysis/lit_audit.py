"""RQ5 literature audit: 'improved YOLO' traffic/AV detection papers (2024-2026) - claimed gains vs reporting of run variability.

Steps (each cached under results/lit_audit/):
  1. harvest  OpenAlex search (no API key; page-number paging), relevance filter on title + abstract
  2. claims   regex extraction of claimed mAP gains from abstracts (value, unit: points vs relative %, metric)
  3. fulltext random OA sample (seeded): PDF text -> does the paper report seeds / repeated runs / SD / CI / tests?
  4. rating   CSV for the manual check by two raters (pre-registered 20% sample; Cohen's kappa)
Usage: python analysis/lit_audit.py [harvest|claims|fulltext|summary|all] [--n_fulltext 120]
"""
import argparse, csv, gzip, io, json, random, re, subprocess, sys, time
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "lit_audit"
OUT.mkdir(parents=True, exist_ok=True)
UA = "array-audit-literature-study/1.0"
QUERIES = ["improved YOLO vehicle detection", "improved YOLO pedestrian detection", "YOLO traffic object detection attention",
           "lightweight YOLO autonomous driving detection", "YOLO small object detection traffic", "YOLO road object detection improved",
           "YOLOv8 improved traffic", "YOLOv5 improved vehicle", "YOLO11 improved detection traffic", "YOLO BDD100K", "YOLO UA-DETRAC",
           "YOLO KITTI improved", "YOLO VisDrone vehicle improved", "YOLO traffic sign detection improved"]
TRAFFIC = re.compile(r"traffic|vehicle|pedestrian|autonomous driv|self-driving|road|intelligent transport|bdd100k|ua-detrac|kitti|"
                     r"cityscapes|visdrone|\bcar\b|cars\b|driving scene|adas", re.I)
YOLO = re.compile(r"\byolo", re.I)


def get(url, binary=False, timeout=60):
    """curl avoids local SSL-store problems; returns bytes or text, or None."""
    p = subprocess.run(["curl", "-sL", "--max-time", str(timeout), "-A", UA, url], capture_output=True)
    if p.returncode or not p.stdout:
        return None
    return p.stdout if binary else p.stdout.decode("utf-8", "replace")


def abstract(inv):
    if not inv:
        return ""
    pos = {p: w for w, ps in inv.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))


def harvest(max_pages=5):
    seen, rows = set(), []
    sel = "id,doi,title,publication_date,type,cited_by_count,abstract_inverted_index,primary_location,best_oa_location,open_access"
    for q in QUERIES:
        for page in range(1, max_pages + 1):
            url = ("https://api.openalex.org/works?per-page=200&page=%d&select=%s&filter=from_publication_date:2024-01-01,"
                   "type:article,title_and_abstract.search:%s" % (page, sel, q.replace(" ", "+")))
            t = get(url)
            try:
                res = json.loads(t)["results"]
            except Exception:
                print("query failed", q, page, (t or "")[:200]); break
            for w in res:
                if w["id"] in seen:
                    continue
                seen.add(w["id"])
                a = abstract(w.get("abstract_inverted_index"))
                text = (w.get("title") or "") + " " + a
                if not (YOLO.search(text) and TRAFFIC.search(text)):
                    continue
                loc, oa = w.get("primary_location") or {}, w.get("best_oa_location") or {}
                rows.append(dict(id=w["id"], doi=w.get("doi"), title=w.get("title"), date=w.get("publication_date"),
                                 cites=w.get("cited_by_count"), venue=((loc.get("source") or {}).get("display_name")),
                                 is_oa=(w.get("open_access") or {}).get("is_oa"), pdf_url=oa.get("pdf_url"), abstract=a))
            if len(res) < 200:
                break
            time.sleep(0.3)
        print(f"{q!r}: total relevant so far {len(rows)}", flush=True)
    json.dump(rows, open(OUT / "papers.json", "w"))
    return rows


NUM = r"(\d{1,2}(?:\.\d{1,3})?)"
CLAIM = [  # (pattern, unit) - value is group 1
    (re.compile(r"(?:mAP|mean average precision|AP)[^.;]{0,60}?(?:improv\w*|increas\w*|rais\w*|boost\w*|higher|gain\w*)[^.;]{0,25}?by\s+"
                + NUM + r"\s*(%|percentage points?|pp|points?)", re.I), None),
    (re.compile(NUM + r"\s*(%|percentage points?|pp)\s+(?:higher|improvement|increase|gain|better)[^.;]{0,40}?(?:mAP|mean average precision)", re.I), None),
    (re.compile(r"(?:mAP|mean average precision)[^.;]{0,40}?(?:improvement|increase|gain) of\s+" + NUM + r"\s*(%|percentage points?|pp)", re.I), None),
]


GAIN = re.compile(r"improv|increas|enhanc|rais|boost|gain|higher|better|outperform|surpass|exceed|rise|up by|percentage[- ]points?", re.I)
MAPW = re.compile(r"\bmAP|mean average precision|\bAP\s*@|\bAP50|\bAP\b", re.I)
FROMTO = re.compile(r"from\s+(\d{1,2}(?:\.\d+)?|0?\.\d+)\s*%?\s+to\s+(\d{1,2}(?:\.\d+)?|0?\.\d+)\s*%?", re.I)
PCT = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d{1,3})?)\s*(%|-?\s?percentage[- ]points?|\s?pp\b)", re.I)


def metric_of(t):
    if re.search(r"0?\.5\s*[:\-–]\s*0?\.95|50\s*[-–:]\s*95", t): return "mAP50-95"
    if re.search(r"mAP\s*@?\s*0?\.5\b|mAP\s*50\b|AP50\b|@\s*0?\.5\b", t, re.I): return "mAP50"
    return "unspecified"


def claims(rows):
    """Sentence-level: a sentence that names mAP/AP and a gain word yields claims.
    'from X to Y' -> exact gain in points (fractions x100). 'N %' / 'N percentage points' -> the stated number;
    a bare % is recorded as 'percent_likely_points' (mAP is itself a %), to be confirmed in the manual rating."""
    for r in rows:
        found = []
        for sent in re.split(r"(?<=[.;])\s+", r["abstract"]):
            if not (MAPW.search(sent) and GAIN.search(sent)):
                continue
            m = FROMTO.search(sent)
            if m:
                x, y = float(m.group(1)), float(m.group(2))
                if x < 1 and y < 1: x, y = 100 * x, 100 * y
                if 0 < y - x < 40:
                    found.append(dict(value=round(y - x, 3), unit="points_exact", metric=metric_of(sent), context=sent[:300]))
                    continue
            m = PCT.search(sent[sent.lower().find("map") if "map" in sent.lower() else 0:]) or PCT.search(sent)
            if m and float(m.group(1)) < 40:
                u = "points" if "point" in m.group(2).lower() or "pp" in m.group(2).lower() else "percent_likely_points"
                found.append(dict(value=float(m.group(1)), unit=u, metric=metric_of(sent), context=sent[:300]))
        r["claims"] = found[:3]
        r["max_claim"] = max((c["value"] for c in found), default=None)
    json.dump(rows, open(OUT / "papers.json", "w"))
    return rows


VAR = {
    "seeds": r"\brandom seeds?\b|\bseeds?\s*(?:=|of|:)?\s*\d|different seeds|\bseeds\b",
    "repeated_runs": r"(?:repeated|independent|multiple)\s+(?:runs|trials|experiments|training)|averaged? over\s+\d+\s+(?:runs|trials|experiments)|\b\d+\s+(?:independent\s+)?runs\b",
    "sd_or_pm": r"standard deviation|\bstd\.?\b|±\s*\d",
    "ci": r"confidence interval|\b95\s*%\s*ci\b",
    "sig_test": r"t-test|wilcoxon|p\s*[<=]\s*0?\.\d|statistically significant|significance test|mann-whitney|anova",
    "random_frame_split": r"random(?:ly)?\s+(?:split|divided|partitioned)[^.]{0,80}(?:frames|images)",
}


STRICT = re.compile(
    r"different (?:random )?seeds|(?:\d+|three|five|ten|several|multiple) (?:different )?(?:random )?seeds"
    r"|(?:repeated|trained|run|conducted|performed|executed|independently)[^.]{0,60}?(?:\d+|three|five|ten) times"
    r"|(?:\d+|three|five|ten) (?:independent |repeated )?(?:training )?(?:runs|trials)"
    r"|(?:mAP|AP|precision|recall)[^.]{0,40}?\d+(?:\.\d+)?\s*±\s*\d", re.I)


def pdf_text(b):
    try:
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(b))
        return " ".join((p.extract_text() or "") for p in r.pages[:30])
    except Exception:
        return ""


def fulltext(rows, n=120, seed=20261216):
    cand = [r for r in rows if r.get("pdf_url") and r.get("max_claim") is not None]  # claim-making papers only
    random.Random(seed).shuffle(cand)
    done = {json.loads(l)["id"] for l in open(OUT / "fulltext.jsonl")} if (OUT / "fulltext.jsonl").exists() else set()
    with open(OUT / "fulltext.jsonl", "a") as f:
        k = len(done)
        for r in cand:
            if k >= n:
                break
            if r["id"] in done:
                continue
            b = get(r["pdf_url"], binary=True, timeout=90)
            if not b or not b.startswith(b"%PDF"):
                continue
            t = pdf_text(b)
            if len(t) < 5000:
                continue
            t = re.sub(r"\s+", " ", t)
            hits = {k2: bool(re.search(p, t, re.I)) for k2, p in VAR.items()}
            m = STRICT.search(t)
            hits["strict_variability"] = bool(m); hits["strict_snippet"] = t[max(0, m.start() - 150): m.end() + 150] if m else ""
            snip = {k2: (lambda m: t[max(0, m.start() - 120): m.end() + 120] if m else "")(re.search(p, t, re.I)) for k2, p in VAR.items()}
            f.write(json.dumps(dict(id=r["id"], doi=r["doi"], title=r["title"], venue=r["venue"], max_claim=r.get("max_claim"),
                                    n_chars=len(t), **hits, snippets=snip)) + "\n")
            f.flush(); k += 1
            print(f"[{k}/{n}] {r['venue']} | {(r['title'] or '')[:70]}", flush=True)


def summary():
    rows = json.load(open(OUT / "papers.json"))
    ft = [json.loads(l) for l in open(OUT / "fulltext.jsonl")] if (OUT / "fulltext.jsonl").exists() else []
    cl = [c for r in rows for c in r.get("claims", [])]
    pts = [c["value"] for c in cl if c["unit"] in ("points", "points_exact")]
    import statistics as S
    s = {"papers_relevant": len(rows), "papers_with_abstract_claim": sum(bool(r.get("claims")) for r in rows),
         "claims_total": len(cl), "claims_in_points": len(pts),
         "median_claim_points": S.median(pts) if pts else None,
         "median_max_claim_any_unit": S.median([r["max_claim"] for r in rows if r.get("max_claim") is not None] or [0]),
         "fulltext_n": len(ft)}
    for k in VAR:
        s[f"fulltext_{k}"] = sum(x[k] for x in ft)
    s["fulltext_strict_variability"] = sum(x.get("strict_variability", False) for x in ft)
    s["fulltext_with_claim"] = sum(x.get("max_claim") is not None for x in ft)
    s["fulltext_any_variability"] = sum(any(x[k] for k in ("seeds", "repeated_runs", "sd_or_pm", "ci")) for x in ft)
    json.dump(s, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", nargs="?", default="all"); ap.add_argument("--n_fulltext", type=int, default=120)
    a = ap.parse_args()
    rows = harvest() if a.step in ("harvest", "all") else json.load(open(OUT / "papers.json"))
    if a.step in ("claims", "all", "harvest"):
        rows = claims(rows)
    if a.step in ("fulltext", "all"):
        fulltext(rows, a.n_fulltext)
    summary()


def kappa(path=None):
    """Cohen's kappa between the two raters on 'reports variability' (0/1), plus agreement with the strict automatic rule."""
    path = path or OUT / "rating_sheet.csv"
    rows = [r for r in csv.DictReader(open(path)) if r["rater1_reports_variability(0/1)"].strip() and r["rater2_reports_variability(0/1)"].strip()]
    if not rows:
        print("rating sheet not filled in yet"); return None
    a = [int(r["rater1_reports_variability(0/1)"]) for r in rows]; b = [int(r["rater2_reports_variability(0/1)"]) for r in rows]
    po = sum(x == y for x, y in zip(a, b)) / len(a); pa, pb = sum(a) / len(a), sum(b) / len(b)
    pe = pa * pb + (1 - pa) * (1 - pb); k = (po - pe) / (1 - pe) if pe < 1 else 1.0
    res = dict(n=len(a), observed_agreement=po, kappa=k, rater1_rate=pa, rater2_rate=pb)
    json.dump(res, open(Path(path).parent / "kappa.json", "w"), indent=1); print(res); return res


def relative_flags():
    """Mark claims whose sentence says the gain is relative ('relative', 'times', 'fold'), which must not be read as points."""
    rows = json.load(open(OUT / "papers.json")); n = 0
    for r in rows:
        for c in r.get("claims", []):
            c["relative_flag"] = bool(re.search(r"\brelative(ly)?\b|\btimes\b|-fold\b", c["context"], re.I)); n += c["relative_flag"]
    json.dump(rows, open(OUT / "papers.json", "w")); print("claims flagged relative:", n); return n


def merge_raters(r1=None, r2=None):
    """Merge the two blind sheets into rating_sheet.csv (by id) and compute Cohen's kappa."""
    r1 = r1 or OUT / "rater1_sheet.csv"; r2 = r2 or OUT / "rater2_sheet.csv"
    key = "reports_variability (1 = yes, 0 = no)"; runs = "n_runs (number, or 1 if single run)"
    a = {r["id"]: r for r in csv.DictReader(open(r1))}; b = {r["id"]: r for r in csv.DictReader(open(r2))}
    rows = list(csv.DictReader(open(OUT / "rating_sheet.csv")))
    for r in rows:
        r["rater1_reports_variability(0/1)"] = a.get(r["id"], {}).get(key, "").strip()
        r["rater2_reports_variability(0/1)"] = b.get(r["id"], {}).get(key, "").strip()
        r["rater1_n_runs"] = a.get(r["id"], {}).get(runs, "").strip(); r["rater2_n_runs"] = b.get(r["id"], {}).get(runs, "").strip()
    with open(OUT / "rating_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return kappa()
