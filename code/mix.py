"""Supervised image mixing controls. Produce training examples, never model inputs at test."""

from __future__ import annotations
import cv2
import numpy as np
from layout import transform, CROSS
import math
import torch
from torch.nn import functional as F


def rectangle(rng, h, w):
    # Uniform retained fraction and a rectangle clipped to the crop.
    hfrac = np.sqrt(1.0 - rng.random())
    a, b = int(h * hfrac) // 2, int(w * hfrac) // 2
    i, j = rng.integers([h, w])
    mask = np.zeros((h, w), bool)
    mask[max(0, i - a) : i + a, max(0, j - b) : j + b] = True
    return mask


def choose(y, rng, method):
    h, w = y.shape
    if method == "cut":
        return rectangle(rng, h, w)
    if method == "class":
        ks = np.unique(y)
        return np.isin(y, rng.choice(ks, len(ks) // 2, replace=False))
    if method in ("paste", "plus", "seal"):
        a = (y >= 3).astype("u1")
        n, cc = cv2.connectedComponents(a, connectivity=4)
        ids = np.arange(1, n)
        use = np.zeros(n, dtype=bool)
        if len(ids):
            use[rng.choice(ids, int(rng.integers(1, n)), replace=False)] = True
        mask = use[cc]
        if method == "plus":
            mask = cv2.dilate(mask.astype("u1"), CROSS) > 0
        return mask
    raise ValueError(method)


def draw(real, seed, method, n):
    rng = np.random.default_rng(seed + 148517)
    views = []
    meta = []
    for j in range(n):
        s = j % len(real)
        o = (s + int(rng.integers(1, max(2, len(real))))) % len(real)
        x, y = real[s]
        g = int(rng.integers(8 if len(y) == y.shape[1] else 4))
        if s == o and not g:
            g = 3
        a, b = (transform(v, g) for v in real[o])
        mask = choose(b, rng, method)
        if method == "seal":
            # Native-grid object control. Exclude all sources that would overlap
            # or directly touch an existing oil component or background.
            q, cc = cv2.connectedComponents(mask.astype("u1"), connectivity=4)
            forbidden = cv2.dilate(((y >= 3) | (y == 0)).astype("u1"), CROSS, iterations=2)
            use = np.ones(q, bool)
            use[np.unique(cc[forbidden > 0])] = False
            use[0] = False
            m = use[cc]
            mask = (cv2.dilate(m.astype("u1"), CROSS) > 0) & (m | (b < 3))
        img = np.where(mask, a, x)
        lab = np.where(mask, b, y)
        views.append((img, lab))
        meta.append([s, o, g, int(mask.sum())])
    return views, meta


class Warp:
    def __init__(self, mode, seed, batch, patch, slots="all"):
        self.mode = mode
        self.slots = slots
        self.n = batch
        self.p = patch
        z = (torch.arange(patch, device="cuda") + 0.5) * 2.0 / patch - 1.0
        self.yy, self.xx = torch.meshgrid(z, z, indexing="ij")
        torch.cuda.manual_seed(99370565 + seed)

    def feed(self, i):
        pass

    def __call__(self, u, v):
        p, n = self.p, self.n
        mode = self.mode
        r = torch.rand(n, 12, 1, 1, device="cuda")
        angle = math.pi / 2 * (r[:, 0] - 0.5) * (r[:, 1] < 0.7)
        scale = 1 + ((0.65 * r[:, 2] - 0.35) * (r[:, 3] < 0.7))
        if mode in ("rigid", "style"):
            scale = torch.ones_like(scale)
        cs = angle.cos() * scale
        sn = angle.sin() * scale
        x = cs * self.xx + sn * self.yy
        y = cs * self.yy - sn * self.xx
        grid = torch.stack((x, y), 1)
        if mode in ("elastic", "strong", "heavy"):
            g = torch.randn(n, 2, 5, 5, device="cuda")
            grid = grid + F.interpolate(g, size=p, mode="bicubic", align_corners=False) * (
                0.065 * r[:, 4:5] * (r[:, 5:6] < 0.6)
            )
        grid = grid.permute(0, 2, 3, 1)
        if mode != "style":
            prev = u
            sy = v
            w = F.grid_sample(u, grid, padding_mode="reflection", align_corners=False)
            q = F.grid_sample(
                v.float(), grid, mode="nearest", padding_mode="reflection", align_corners=False
            )
            mask = r[:, 6:7] < 0.8
            u = torch.where(mask, w, prev)
            v = torch.where(mask, q.long(), sy)
        if mode in ("style", "strong", "heavy"):
            gain = (r[:, 7:8] - 0.5) * 0.35 + 1.0
            bias = (r[:, 8:9] - 0.5) * 0.20
            noise = torch.randn_like(u) * 0.075 * r[:, 9:10] * (r[:, 10:11] < 0.5)
            u = torch.where(r[:, 11:12] < 0.65, gain * u + bias + noise, u)
        return u, v
