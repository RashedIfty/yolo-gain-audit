import os, sys, torch, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from modules import SE, ECA, CoordAtt, SimAM, EMA, BiConcat, register
import build_models as bm


@pytest.mark.parametrize("M", [SE, ECA, CoordAtt, SimAM, EMA])
def test_shape_preserved(M):
    x = torch.randn(2, 64, 20, 24)
    assert M(64)(x).shape == x.shape


def test_biconcat():
    y = BiConcat(1, 3)([torch.randn(1, 8, 4, 4), torch.randn(1, 16, 4, 4)])
    assert y.shape == (1, 24, 4, 4)


@pytest.mark.parametrize("arm", list(bm.all_arms()))
def test_arm_builds_and_runs(arm, tmp_path):
    from ultralytics.nn.tasks import DetectionModel
    register(bifpn=(arm == "bifpn"))
    p = tmp_path / f"{arm}.yaml"
    import yaml; yaml.safe_dump(bm.all_arms()[arm], open(p, "w"), sort_keys=False)
    m = DetectionModel(str(p), nc=10, verbose=False)
    nl = 4 if arm == "p2" else 3
    assert m.model[-1].nl == nl
    n = sum(q.numel() for q in m.parameters())
    assert 2.0e6 < n < 3.5e6, n  # YOLO11n is about 2.6M parameters at nc=80
    m.train()
    out = m(torch.randn(1, 3, 256, 256))
    assert len(out) == nl
    if arm in bm.ATT:
        names = {type(x).__name__ for x in m.model}
        assert bm.ATT[arm][0] in names
