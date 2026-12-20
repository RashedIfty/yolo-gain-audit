"""UA-DETRAC (annotated train sequences) -> two YOLO sets with identical frames and different split units.

  detrac_seq   : split by sequence (no shared scene or vehicle across splits), the main protocol
  detrac_frame : the same frames split at random by frame (leaky), used only for the leakage experiment
Every `--stride`-th frame is kept. Ignored regions are filled with grey in the images, as the benchmark specifies.
Classes: car, bus, van, others. Usage:
  python prep_detrac.py --images <DETRAC-Images> --xml <DETRAC-Train-Annotations-XML> --out <dir>
"""
import argparse, csv, random, xml.etree.ElementTree as ET
from pathlib import Path

NAMES = ["car", "bus", "van", "others"]
W, H = 960, 540


def parse(xml):
    r = ET.parse(xml).getroot()
    ig = r.find("ignored_region")
    ign = [tuple(float(b.get(k)) for k in ("left", "top", "width", "height")) for b in ig.iter("box")] if ig is not None else []
    frames = {}
    for fr in r.iter("frame"):
        boxes = []
        for t in fr.iter("target"):
            b, at = t.find("box"), t.find("attribute")
            c = at.get("vehicle_type") if at is not None else "others"
            boxes.append((NAMES.index(c) if c in NAMES else 3, *(float(b.get(k)) for k in ("left", "top", "width", "height"))))
        frames[int(fr.get("num"))] = boxes
    return frames, ign


def emit(items, split, out, masks):
    import cv2
    (out / "images" / split).mkdir(parents=True, exist_ok=True); (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for seq, num, src, boxes in items:
        stem = f"{seq}_{num:05d}"
        im = cv2.imread(str(src))
        for (l, t, w, h) in masks[seq]:
            im[int(t):int(t + h), int(l):int(l + w)] = 114
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(
            f"{c} {(l+w/2)/W:.6f} {(t+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}" for c, l, t, w, h in boxes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--xml", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=10); ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--frac", default="0.7,0.1,0.2")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    fr = [float(x) for x in a.frac.split(",")]
    xmls = {p.stem: p for d in a.xml.split(",") for p in Path(d).glob("*.xml")}  # comma-separated dirs
    items, masks, seqs = [], {}, sorted(xmls)
    for s in seqs:
        frames, masks[s] = parse(xmls[s])
        for num in sorted(frames)[:: a.stride]:
            src = Path(a.images) / s / f"img{num:05d}.jpg"
            if src.exists():
                items.append((s, num, src, frames[num]))
    rng.shuffle(seqs)
    n1, n2 = round(fr[0] * len(seqs)), round((fr[0] + fr[1]) * len(seqs))
    part = {s: ("train" if i < n1 else "val" if i < n2 else "test") for i, s in enumerate(seqs)}
    seq_split = {sp: [x for x in items if part[x[0]] == sp] for sp in ("train", "val", "test")}
    shuf = items[:]; rng.shuffle(shuf)  # frame split with the same split sizes as the sequence split
    k1, k2 = len(seq_split["train"]), len(seq_split["train"]) + len(seq_split["val"])
    frame_split = {"train": shuf[:k1], "val": shuf[k1:k2], "test": shuf[k2:]}
    for name, sp in (("detrac_seq", seq_split), ("detrac_frame", frame_split)):
        o = Path(a.out) / name
        for k, v in sp.items():
            emit(v, k, o, masks)
        (o / "data.yaml").write_text(f"path: {o.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                     f"names: {dict(enumerate(NAMES))}\n")
        with open(o / "split_index.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["split", "sequence", "frame", "n_boxes"])
            for k, v in sp.items():
                w.writerows((k, s, n, len(b)) for s, n, _, b in v)
        print(name, {k: len(v) for k, v in sp.items()})


if __name__ == "__main__":
    main()
