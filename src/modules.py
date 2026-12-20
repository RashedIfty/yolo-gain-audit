"""Plug-in modules audited in the paper. Channel-preserving modules take c1 as their first arg.

In the YAMLs, c1 is passed as the string 'c2'. Ultralytics' parse_model (pinned 8.3.253) resolves it
from its locals to the previous layer's output channels. Call register() before building a model.
"""
import math
import torch
import torch.nn as nn


class SE(nn.Module):  # Hu et al. 2018
    def __init__(self, c1, r=16):
        super().__init__()
        m = max(c1 // r, 8)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c1, m, 1), nn.SiLU(), nn.Conv2d(m, c1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class ECA(nn.Module):  # Wang et al. 2020, adaptive kernel size
    def __init__(self, c1, gamma=2, b=1):
        super().__init__()
        k = int(abs((math.log2(c1) + b) / gamma))
        k = k if k % 2 else k + 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        y = self.conv(self.pool(x).squeeze(-1).transpose(1, 2)).transpose(1, 2).unsqueeze(-1)
        return x * torch.sigmoid(y)


class CoordAtt(nn.Module):  # Hou et al. 2021
    def __init__(self, c1, r=32):
        super().__init__()
        m = max(8, c1 // r)
        self.conv1 = nn.Sequential(nn.Conv2d(c1, m, 1), nn.BatchNorm2d(m), nn.Hardswish())
        self.ch, self.cw = nn.Conv2d(m, c1, 1), nn.Conv2d(m, c1, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        xh, xw = x.mean(3, keepdim=True), x.mean(2, keepdim=True).permute(0, 1, 3, 2)
        y = self.conv1(torch.cat([xh, xw], 2))
        yh, yw = torch.split(y, [h, w], 2)
        return x * torch.sigmoid(self.ch(yh)) * torch.sigmoid(self.cw(yw.permute(0, 1, 3, 2)))


class SimAM(nn.Module):  # Yang et al. 2021, parameter-free; c1 accepted for a uniform interface
    def __init__(self, c1=None, lam=1e-4):
        super().__init__()
        self.lam = lam

    def forward(self, x):
        n = x.shape[2] * x.shape[3] - 1
        d = (x - x.mean((2, 3), keepdim=True)).pow(2)
        return x * torch.sigmoid(d / (4 * (d.sum((2, 3), keepdim=True) / n + self.lam)) + 0.5)


class EMA(nn.Module):  # Ouyang et al. 2023, efficient multi-scale attention
    def __init__(self, c1, groups=8):
        super().__init__()
        assert c1 % groups == 0
        self.g, cg = groups, c1 // groups
        self.gn = nn.GroupNorm(cg, cg)
        self.c1x1, self.c3x3 = nn.Conv2d(cg, cg, 1), nn.Conv2d(cg, cg, 3, padding=1)

    def forward(self, x):
        b, c, h, w = x.shape
        gx = x.reshape(b * self.g, -1, h, w)
        xh, xw = gx.mean(3, keepdim=True), gx.mean(2, keepdim=True).permute(0, 1, 3, 2)
        hw = self.c1x1(torch.cat([xh, xw], 2))
        xh, xw = torch.split(hw, [h, w], 2)
        x1 = self.gn(gx * xh.sigmoid() * xw.permute(0, 1, 3, 2).sigmoid())
        x2 = self.c3x3(gx)
        a1 = torch.softmax(x1.mean((2, 3)).unsqueeze(1), -1) @ x2.reshape(b * self.g, x2.shape[1], -1)
        a2 = torch.softmax(x2.mean((2, 3)).unsqueeze(1), -1) @ x1.reshape(b * self.g, x1.shape[1], -1)
        wts = (a1 + a2).reshape(b * self.g, 1, h, w)
        return (gx * wts.sigmoid()).reshape(b, c, h, w)


class BiConcat(nn.Module):
    """BiFPN-style fast normalised weighted fusion (Tan et al. 2020), followed by concatenation.

    It replaces Concat in the neck: tasks.Concat is swapped, so the channel bookkeeping stays the same.
    """

    def __init__(self, dimension=1, n=3, eps=1e-4):
        super().__init__()
        self.d, self.eps, self.w = dimension, eps, nn.Parameter(torch.ones(n))

    def forward(self, x):
        w = torch.relu(self.w[: len(x)])
        w = w / (w.sum() + self.eps)
        return torch.cat([wi * xi for wi, xi in zip(w, x)], self.d)


CUSTOM = {"SE": SE, "ECA": ECA, "CoordAtt": CoordAtt, "SimAM": SimAM, "EMA": EMA}


def register(bifpn=False):
    import ultralytics.nn.tasks as t
    from ultralytics.nn.modules.conv import CBAM
    t.CBAM = CBAM
    for k, v in CUSTOM.items():
        setattr(t, k, v)
    if bifpn:
        t.Concat = BiConcat  # both the YAML name lookup and the `m is Concat` branch resolve to BiConcat
