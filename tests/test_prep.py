import json, subprocess, sys, numpy as np, cv2
from pathlib import Path
R = Path(__file__).resolve().parents[1]

def test_bdd(tmp_path):
    for sp, n in (("train", 30), ("val", 12)):
        (tmp_path / "img" / sp).mkdir(parents=True)
        L = []
        for i in range(n):
            cv2.imwrite(str(tmp_path / "img" / sp / f"{sp}{i}.jpg"), np.zeros((720, 1280, 3), np.uint8))
            L.append({"name": f"{sp}{i}.jpg", "attributes": {"timeofday": ["daytime", "night"][i % 2], "weather": "clear"},
                      "labels": [{"category": "person", "box2d": {"x1": 10, "y1": 20, "x2": 30, "y2": 80}},
                                 {"category": "drivable area", "poly2d": []}]})
        json.dump(L, open(tmp_path / f"{sp}.json", "w"))
    subprocess.run([sys.executable, R / "src/prep_bdd.py", "--images", tmp_path / "img", "--labels_train", tmp_path / "train.json",
                    "--labels_val", tmp_path / "val.json", "--out", tmp_path / "o", "--n_train", "20", "--n_val", "6", "--n_test", "10"], check=True)
    o = tmp_path / "o"
    assert len(list((o / "images/train").glob("*.jpg"))) == 20 and len(list((o / "labels/test").glob("*.txt"))) == 10
    c, x, y, w, h = map(float, (o / "labels/train").glob("*.txt").__next__().read_text().split())
    assert c == 0 and abs(x - 20 / 1280) < 1e-5 and abs(h - 60 / 720) < 1e-5
    assert not set((o / "splits/train.txt").read_text().split()) & set((o / "splits/val.txt").read_text().split())

def test_detrac(tmp_path):
    for s in range(10):
        seq = f"MVI_{s:05d}"; (tmp_path / "img" / seq).mkdir(parents=True)
        fr = "".join(f'<frame num="{n}"><target_list><target id="1"><box left="100" top="50" width="40" height="20"/>'
                     f'<attribute vehicle_type="bus"/></target></target_list></frame>' for n in range(1, 21))
        (tmp_path / "xml").mkdir(exist_ok=True)
        (tmp_path / "xml" / f"{seq}.xml").write_text(f'<sequence name="{seq}"><ignored_region><box left="0" top="0" width="10" height="10"/></ignored_region>{fr}</sequence>')
        for n in range(1, 21):
            cv2.imwrite(str(tmp_path / "img" / seq / f"img{n:05d}.jpg"), np.full((540, 960, 3), 255, np.uint8))
    subprocess.run([sys.executable, R / "src/prep_detrac.py", "--images", tmp_path / "img", "--xml", tmp_path / "xml",
                    "--out", tmp_path / "o", "--stride", "5"], check=True)
    import csv
    seqsplit = {}
    for r in csv.DictReader(open(tmp_path / "o/detrac_seq/split_index.csv")):
        seqsplit.setdefault(r["sequence"], set()).add(r["split"])
    assert all(len(v) == 1 for v in seqsplit.values())  # no sequence crosses splits
    fs = {}
    for r in csv.DictReader(open(tmp_path / "o/detrac_frame/split_index.csv")):
        fs.setdefault(r["sequence"], set()).add(r["split"])
    assert any(len(v) > 1 for v in fs.values())  # the frame split leaks sequences
    im = cv2.imread(str(next((tmp_path / "o/detrac_seq/images/train").glob("*.jpg"))))
    assert abs(int(im[5, 5, 0]) - 114) <= 3 and im[300, 500, 0] > 200  # ignored region masked
    lab = next((tmp_path / "o/detrac_seq/labels/train").glob("*.txt")).read_text().split()
    assert lab[0] == "1"
