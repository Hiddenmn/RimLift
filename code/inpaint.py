"""Supervised outpainting control: preserve measured CT on oil and its first ring.

It uses the same image dimensions, residual U-Net, water target, mask context,
optimizer and sampler as the low-information augmentor. It receives every
intensity on the moved fragment instead of a scalar for a group.
"""

from __future__ import annotations
import math
import cv2
import numpy as np
import torch
from torch.nn import functional as F
import layout, network, context, learner
from supply import Batch


def measured(x, y):
    known = cv2.dilate((y >= 3).view("u1"), layout.CROSS).view(bool)
    return np.where(known, x, 0.0)


class Outpaint(context.Context):
    def __init__(self, real, seed, steps=1500, reverse=20):
        super().__init__(real, seed, "photo", "rim", steps=steps, reverse=reverse)
        torch.manual_seed(seed + 28348)
        self.net = network.RenderNet(11, 2).to("cuda", memory_format=torch.channels_last)

    def fields(self, q, g):
        cond, both = self.condition(q)
        valid = ((q == 4) | (q == 0)).float()
        return torch.cat((cond, g), 1), torch.cat((valid, both[:, 1:]), 1)

    def fit(self):
        data = []
        side = []
        loc = []
        dist = []
        for x, y in self.real:
            data.append((x, context.observed(y)))
            side.append(measured(x, y).ravel())
            loc.append(np.flatnonzero(y.ravel() >= 3))
            dist.append(context.distance(y).ravel())
        m = self.bs
        crop = learner.Crops(data, m, self.dim)
        crop.sites = loc
        dists = torch.as_tensor(np.concatenate(dist), device="cuda")
        level = torch.as_tensor(np.concatenate(side), device="cuda")
        tape = crop.schedule(self.seed + 54346, self.steps, len(data), "only")
        sel = torch.empty_like(tape[0])

        def feed(i):
            sel.copy_(tape[i])

        def forward():
            x, q = crop.get(sel)
            o, a, b = sel[:, :, None, None].unbind()
            idx = (o + a * crop.sy + b * crop.sx).ravel()
            d = dists.index_select(0, idx).view_as(x)
            lift = level.index_select(0, idx).view_as(x)
            cond, active = self.fields(q, lift)
            signal = torch.cat((x, d), 1) * active
            angle = (torch.arange(m, device="cuda") + torch.rand(m, device="cuda")) * (
                math.pi / (2 * m)
            )
            c = angle.cos()[:, None, None, None]
            s = angle.sin()[:, None, None, None]
            eps = torch.randn_like(signal) * active
            z = c * signal + s * eps
            v = self.predict(z, cond, c, s)
            return ((v - (c * eps - s * signal)).square() * active).sum() / active.sum()

        curve = learner.training_loop(self.net, forward, feed, self.steps, 0.0017, 1.0e-4)
        self.net.eval()
        return curve

    @torch.inference_mode()
    def sample_from(self, q, g):
        _, h, w = q.shape
        lab = torch.as_tensor(q, device="cuda")[:, None].long()
        lev = torch.as_tensor(g, device="cuda")[:, None]
        cond, active = self.fields(lab, lev)
        z = torch.randn_like(active) * active
        pad = (0, (-w) % 8, 0, (-h) % 8)
        if any(pad):
            cond = F.pad(cond, pad, mode="reflect")
        da = 0.5 * math.pi / self.reverse
        for k in range(self.reverse, 0, -1):
            c, s = (z.new_full((1, 1, 1, 1), a) for a in (math.cos(da * k), math.sin(da * k)))
            pert = F.pad(z, pad, mode="reflect") if any(pad) else z
            pred = self.predict(pert, cond, c, s)[:, :, :h, :w]
            z = active * (math.cos(da) * z - math.sin(da) * pred)
        z[:, :1] += lev
        if not torch.isfinite(z).all():
            raise FloatingPointError("outpaint")
        return z.cpu().numpy()


def generate(bank):
    hp = bank.options
    panels, source = bank.recompose(hp.get("load", 2.0), hp.get("power", 0.5))
    key = "outpaint"
    net = bank.renderer(
        key,
        lambda: Outpaint(
            bank.real, bank.seed, hp.get("joint_steps", 1500), hp.get("joint_reverse", 20)
        ),
    )
    torch.manual_seed(88121 + bank.seed)
    out = []
    lengths = []
    for i in range(0, len(panels), 2):
        group = panels[i : i + 2]
        masks = [p.labels for p in group]
        oil = np.stack(masks) >= 3
        q = np.stack([context.observed(y) for y in masks])
        anchor = np.stack([measured(bank.scale(p.intensity), p.labels) for p in group])
        result = net.sample_from(q, anchor)
        for y, o, m, u, (x, d), p in zip(masks, oil, q, anchor, result, group):
            wet = y.copy()
            wet[m == 4] = 1 + (d[m == 4] > 0).astype("u1")
            np.testing.assert_equal(x[p.known], u[p.known])
            np.testing.assert_equal(m[~p.known], np.where(y[~p.known] > 0, 4, 0))
            assert np.array_equal(y == 0, wet == 0)
            assert np.array_equal(o, wet >= 3) and np.array_equal(y[o], wet[o])
            assert np.array_equal(layout.body_faces(y), layout.body_faces(wet))
            lengths.append(int(p.known.sum()))
            out.append((x, wet))
    return Batch(out, record=dict(**source, generator=bank.generators[key], known_ct=lengths))
