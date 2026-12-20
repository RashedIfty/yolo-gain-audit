"""Run one manifest row: train (or fork), then evaluate on the test split. Writes <out>/<run_id>/done.json.

Seeds:
  seed       Ultralytics `seed` (model initialisation and main-process RNG).
  data_seed  Replaces Ultralytics' hard-coded dataloader generator seed (6148914691236517205),
             which otherwise fixes shuffle order and worker augmentation streams across `seed` values.
             Empty means the library default (the 'standard practice' arm).
"""
import argparse, csv, inspect, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
CONST = "6148914691236517205"
DEVICE = "0"  # physical GPU index; set from --device (Ultralytics overrides CUDA_VISIBLE_DEVICES itself)


def patch_data_seed(data_seed):
    import ultralytics.data.build as B
    import ultralytics.models.yolo.detect.train as T
    src = inspect.getsource(B.build_dataloader)
    assert CONST in src, "pinned Ultralytics changed build_dataloader; re-check the patch"
    exec(compile(src.replace(CONST, str(int(data_seed))), B.__file__, "exec"), B.__dict__)
    T.build_dataloader = B.build_dataloader
    import ultralytics.data as D
    D.build_dataloader = B.build_dataloader


def transfer_coco(model, yaml_path, weights="yolo11n.pt"):
    """Copy COCO-pretrained weights layer by layer through the YAML's transfer_map (shape-checked)."""
    import torch, yaml
    from ultralytics import YOLO
    if Path(yaml_path).exists():
        tmap = {int(k): int(v) for k, v in yaml.safe_load(open(yaml_path)).get("transfer_map", {}).items()}
    else:  # a stock Ultralytics architecture (e.g. yolov8n.yaml): identical layer order, so map one-to-one
        tmap = {i: i for i in range(len(model.model.model))}
    src = YOLO(weights).model.state_dict()
    dst = model.model.state_dict()
    new, n = {}, 0
    for k, v in src.items():
        p = k.split(".")
        if p[0] == "model" and int(p[1]) in tmap:
            k2 = ".".join(["model", str(tmap[int(p[1])])] + p[2:])
            if k2 in dst and dst[k2].shape == v.shape:
                new[k2] = v; n += 1
    model.model.load_state_dict(new, strict=False)
    return n, len(dst)


def resolve_data(data, out):
    """If the yaml's absolute `path` is stale (dataset mounted elsewhere), write a copy pointing at its own folder."""
    import yaml
    d = yaml.safe_load(open(data))
    if Path(str(d.get("path", ""))).exists():
        return data
    d["path"] = str(Path(data).resolve().parent)
    p = Path(out) / "data_resolved.yaml"
    yaml.safe_dump(d, open(p, "w"), sort_keys=False)
    return str(p)


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        v = SRC.parent / "VERSION"
        return v.read_text().strip() if v.exists() else "unknown"


def eval_test(weights, data, imgsz, out, tag, save_preds=False, **kw):
    kw.setdefault("device", DEVICE)
    """Return test-split metrics; optionally save per-image predictions for the paired bootstrap."""
    import numpy as np
    from ultralytics import YOLO
    m = YOLO(weights)
    r = m.val(data=data, split="test", imgsz=imgsz, batch=32, conf=0.001, iou=0.7, plots=False, save_json=save_preds,
              verbose=False, project=str(out), name=f"val_{tag}", exist_ok=True, **kw)
    res = {"map": float(r.box.map), "map50": float(r.box.map50), "mp": float(r.box.mp), "mr": float(r.box.mr),
           "per_class_map": [float(x) for x in r.box.maps]}
    if save_preds:  # predictions from the same pass (COCO-style json, image_id = file stem), gzipped
        import gzip
        pj = Path(r.save_dir) / "predictions.json"
        if pj.exists():
            with open(pj, "rb") as f, gzip.open(Path(out) / f"preds_{tag}.json.gz", "wb") as g:
                g.write(f.read())
    return res


def _test_images(data):
    import yaml
    d = yaml.safe_load(open(data))
    root = Path(d.get("path", Path(data).parent))
    t = d["test"]
    return str(root / t) if not str(t).endswith(".txt") else [l.strip() for l in open(root / t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_root", default="")  # substituted for {DATA} in manifest data paths
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    global DEVICE
    DEVICE = a.device
    row = next(r for r in csv.DictReader(open(a.manifest)) if r["run_id"] == a.run_id)
    out = Path(a.out) / a.run_id
    if (out / "done.json").exists():
        print("skip (done)", a.run_id); return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = resolve_data(row["data"].replace("{DATA}", a.data_root), out)
    E, imgsz = int(row["epochs"]), int(row["imgsz"])

    from modules import register
    register(bifpn=(row["arm"] == "bifpn"))
    if row.get("data_seed"):
        patch_data_seed(row["data_seed"])
    from ultralytics import YOLO
    common = dict(data=data, imgsz=imgsz, batch=int(row["batch"]), workers=int(row["workers"]), device=a.device,
                  seed=int(row["seed"]), deterministic=row.get("deterministic", "0") == "1", cache=row.get("cache", "ram"),
                  project=str(out), name="train", exist_ok=True, plots=False, val=True, amp=True,
                  save_period=int(row["save_period"]), verbose=False)
    for k, cast in (("optimizer", str), ("lr0", float), ("momentum", float)):  # explicit optimiser (else library 'auto')
        if row.get(k):
            common[k] = cast(row[k])

    if row["kind"] == "fork":  # continue a parent checkpoint with a new data_seed; init, optimiser and EMA are inherited
        import torch
        parent = Path(a.out) / row["parent"] / "train" / "weights" / f"epoch{row['fork_epoch']}.pt"
        ck = torch.load(parent, map_location="cpu", weights_only=False)
        ck["train_args"].update(project=str(out), name="train", save_dir=str(out / "train"), data=data,
                                device=a.device, exist_ok=True)
        (out / "train" / "weights").mkdir(parents=True, exist_ok=True)
        start = out / "train" / "weights" / "last.pt"
        torch.save(ck, start)
        YOLO(str(start)).train(resume=str(start))
        info = {"transferred": None}
    else:
        model = YOLO(row["model_yaml"].replace("{CODE}", str(SRC.parent)))
        info = {}
        if row["init"] == "coco":
            info["transferred"] = transfer_coco(model, row["model_yaml"].replace("{CODE}", str(SRC.parent)),
                                                row.get("coco_weights") or "yolo11n.pt")
            model.ckpt = {"transferred": True}  # non-empty, so Model.train passes these weights on instead of rebuilding
        model.train(epochs=E, pretrained=False, **common)

    w = out / "train" / "weights"
    res = {"row": row, "git": git_hash(), "python": platform.python_version(), **info}
    import ultralytics, torch
    res["versions"] = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                       "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    res["train_seconds"] = time.time() - t0
    res["test_last"] = eval_test(str(w / "last.pt"), data, imgsz, out, "last", save_preds=True)
    if (w / "best.pt").exists():
        res["test_best_on_val"] = eval_test(str(w / "best.pt"), data, imgsz, out, "best")
    # forking-path extras for RQ3 (metrics only)
    res["test_by_epoch"] = {p.stem: eval_test(str(p), data, imgsz, out, p.stem)["map"]
                            for p in sorted(w.glob("epoch*.pt")) if int(p.stem[5:]) % int(row.get("eval_every") or 4) == 0} if row.get("eval_epochs", "1") == "1" else {}
    if row.get("extras", "1") == "1":
        res["test_imgsz"] = {s: eval_test(str(w / "last.pt"), data, s, out, f"sz{s}")["map"]
                             for s in (int(round(imgsz * 0.75 / 32)) * 32, int(round(imgsz * 1.25 / 32)) * 32)}
        res["test_tta"] = eval_test(str(w / "last.pt"), data, imgsz, out, "tta", augment=True)["map"]
    csvp = out / "train" / "results.csv"
    if csvp.exists():
        shutil.copy(csvp, out / "train_curve.csv")
    if row.get("keep_weights", "0") != "1":  # keep last.pt and fork-point checkpoints; drop the rest to save output space
        keep = {"last.pt"} | {f"epoch{e}.pt" for e in row.get("keep_epochs", "").split(";") if e}
        for p in w.glob("*.pt"):
            if p.name not in keep:
                p.unlink()
    for p in out.glob("val_*"):
        shutil.rmtree(p, ignore_errors=True)
    res["total_seconds"] = time.time() - t0
    json.dump(res, open(out / "done.json", "w"), indent=1)
    print("done", a.run_id, f"{res['total_seconds']/3600:.2f} h", res["test_last"]["map"])


if __name__ == "__main__":
    main()
