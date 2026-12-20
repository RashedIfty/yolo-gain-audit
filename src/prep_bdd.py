"""BDD100K (det) -> YOLO subset: stratified train/val from the official train split, test from the official val split.

Handles both label formats: 2018 v1 (one JSON list per split, 'box2d') and the 2020 det JSONs.
Writes <out>/{images,labels}/{train,val,test}, data.yaml, splits/*.txt and attributes.csv (time of day, weather,
scene, box counts) for slice analyses. Usage:
  python prep_bdd.py --images <dir containing train/ and val/> --labels_train <json> --labels_val <json> --out <dir>
"""
import argparse, csv, json, random, shutil
from collections import defaultdict
from pathlib import Path

NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
ALIAS = {"person": "pedestrian", "motor": "motorcycle", "bike": "bicycle"}
W, H = 1280, 720


def load(p):
    d = json.load(open(p))
    return d if isinstance(d, list) else d.get("frames", d)


def strat_sample(items, n, rng):
    """Take n items with proportional allocation across (timeofday, weather) strata; seeded."""
    g = defaultdict(list)
    for it in items:
        a = it.get("attributes", {})
        g[(a.get("timeofday", "undefined"), a.get("weather", "undefined"))].append(it)
    out, tot = [], len(items)
    for k in sorted(g):
        rng.shuffle(g[k])
        out += g[k][: round(n * len(g[k]) / tot)]
    rng.shuffle(out)
    return out[:n]


def write(items, split, img_dir, out, attrs):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for it in items:
        src = img_dir / it["name"]
        if not src.exists():
            continue
        stem = Path(it["name"]).stem
        shutil.copy(src, out / "images" / split / src.name)
        lines, small = [], 0
        for l in it.get("labels") or []:
            c = ALIAS.get(l.get("category"), l.get("category"))
            b = l.get("box2d")
            if c not in NAMES or not b:
                continue
            x1, y1, x2, y2 = (max(0, min(v, m)) for v, m in zip((b["x1"], b["y1"], b["x2"], b["y2"]), (W, H, W, H)))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            small += (x2 - x1) * (y2 - y1) < 32 * 32
            lines.append(f"{NAMES.index(c)} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
        a = it.get("attributes", {})
        attrs.append(dict(split=split, image=stem, timeofday=a.get("timeofday"), weather=a.get("weather"),
                          scene=a.get("scene"), n_boxes=len(lines), n_small=small))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--labels_train", required=True)
    ap.add_argument("--labels_val", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=20000); ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=5000); ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()
    rng, out, img = random.Random(a.seed), Path(a.out), Path(a.images)
    tr = [x for x in load(a.labels_train) if x.get("labels")]
    va = [x for x in load(a.labels_val) if x.get("labels")]
    pool = strat_sample(tr, a.n_train + a.n_val, rng)
    attrs = []
    write(pool[: a.n_train], "train", img / "train", out, attrs)
    write(pool[a.n_train:], "val", img / "train", out, attrs)
    write(strat_sample(va, a.n_test, rng), "test", img / "val", out, attrs)
    (out / "splits").mkdir(exist_ok=True)
    for s in ("train", "val", "test"):
        (out / "splits" / f"{s}.txt").write_text("\n".join(r["image"] for r in attrs if r["split"] == s))
    with open(out / "attributes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(attrs[0])); w.writeheader(); w.writerows(attrs)
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"names: {dict(enumerate(NAMES))}\n")
    print({s: sum(r["split"] == s for r in attrs) for s in ("train", "val", "test")})


if __name__ == "__main__":
    main()
