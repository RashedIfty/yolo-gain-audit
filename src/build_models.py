"""Generate the model YAMLs for every audited arm from the pinned yolo11.yaml (pre-registered placements).

Attention arms: one module after each neck output (layers 16, 19, 22), just before Detect.
BiFPN arm: weighted fusion at every neck Concat, plus a same-scale skip from backbone P4 into the P4 output node.
P2 arm: an extra stride-4 level, following Ultralytics' yolov8-p2 pattern.
"""
import copy, os, sys, yaml
import ultralytics

BASE = os.path.join(os.path.dirname(ultralytics.__file__), "cfg/models/11/yolo11.yaml")
ATT = {"se": ("SE", []), "cbam": ("CBAM", [7]), "eca": ("ECA", []), "coordatt": ("CoordAtt", []),
       "simam": ("SimAM", []), "ema": ("EMA", [8])}


def load():
    d = yaml.safe_load(open(BASE))
    d["scale"] = "n"
    d["transfer_map"] = {i: i for i in range(len(d["backbone"]) + len(d["head"]))}  # pretrained index -> new index
    return d


def insert_after(d, after, layer):
    """Insert `layer` after each absolute index in `after`; remap every absolute 'from' index."""
    L = d["backbone"] + d["head"]
    nb = len(d["backbone"])
    old2new, out = {}, []
    for i, l in enumerate(L):
        old2new[i] = len(out)
        out.append(copy.deepcopy(l))
        if i in after:
            out.append(copy.deepcopy(layer))
            old2new[i] = len(out) - 1  # consumers of layer i now read the attention output

    def remap(f, pos):
        if isinstance(f, list):
            return [remap(x, pos) for x in f]
        return f if f < 0 else old2new[f]

    for j, l in enumerate(out):
        if l[0] != -1:
            l[0] = remap(l[0], j)
    nb_new = nb + sum(1 for i in after if i < nb)  # layers inserted inside the backbone lengthen it
    d["backbone"], d["head"] = out[:nb_new], out[nb_new:]
    d["transfer_map"] = {i: old2new[i] if i not in after else old2new[i] - 1 for i in range(len(L))}
    return d


def attention(name, where="neck", scale="n"):
    """where='neck': after the three neck outputs (main arms); 'backbone': after the backbone C3k2 blocks at P3/P4/P5
    (layers 4, 6, 8), the other common placement in the literature (exploratory placement check)."""
    m, extra = ATT[name]
    args = ["c2", *extra] if m != "CBAM" else ["c2", 7]
    d = load(); d["scale"] = scale
    return insert_after(d, {16, 19, 22} if where == "neck" else {4, 6, 8}, [-1, 1, m, args])


def bifpn():
    d = load()
    d["head"][7][0] = [-1, 13, 6]  # P4 output node: down(P3), P4_td, P4_in
    return d


def p2():
    d = load()
    h = d["head"]
    d["head"] = h[:6] + [
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 2], 1, "Concat", [1]],
        [-1, 2, "C3k2", [128, False]],  # 19 (P2/4)
        [-1, 1, "Conv", [128, 3, 2]],
        [[-1, 16], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, False]],  # 22 (P3)
        [-1, 1, "Conv", [256, 3, 2]],
        [[-1, 13], 1, "Concat", [1]],
        [-1, 2, "C3k2", [512, False]],  # 25 (P4)
        [-1, 1, "Conv", [512, 3, 2]],
        [[-1, 10], 1, "Concat", [1]],
        [-1, 2, "C3k2", [1024, True]],  # 28 (P5)
        [[19, 22, 25, 28], 1, "Detect", ["nc"]],
    ]
    d["transfer_map"] = {i: i for i in range(17)}  # backbone + first two neck stages are unchanged
    return d


def scaled(d, scale):
    d["scale"] = scale
    return d


def all_arms():
    arms = {"baseline": load(), "bifpn": bifpn(), "p2": p2()}
    arms.update({k: attention(k) for k in ATT})
    # exploratory (post-reset): backbone placement of CBAM and EMA; YOLO11s versions of baseline, EMA (neck) and P2
    arms.update({"cbambb": attention("cbam", "backbone"), "emabb": attention("ema", "backbone")})
    return arms


def all_arms_s():
    return {"sbaseline": scaled(load(), "s"), "sema": attention("ema", scale="s"), "sp2": scaled(p2(), "s")}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "configs/models"
    os.makedirs(out, exist_ok=True)
    for k, d in all_arms().items():
        yaml.safe_dump(d, open(f"{out}/yolo11n-{k}.yaml", "w"), sort_keys=False)
    for k, d in all_arms_s().items():
        yaml.safe_dump(d, open(f"{out}/yolo11s-{k[1:]}.yaml", "w"), sort_keys=False)
    print("wrote", len(all_arms()) + len(all_arms_s()), "YAMLs to", out)
