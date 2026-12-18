"""Control: apply an intensity correction to a CT diffusion fitted on uncentred images."""

from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
import cv2
import layout, context, contact_path
from bridge import tube
from supply import Batch, views


@torch.inference_mode()
def paint(net, panels, scale, seed, rule="path", radius=2, steps=12, leak=0.25):
    torch.manual_seed(88121 + seed)
    out = []
    traces = []
    for i in range(0, len(panels), 2):
        group = panels[i : i + 2]
        masks = [p.labels for p in group]
        h, w = masks[0].shape
        q = np.stack([context.observed(v, net.mask) for v in masks])
        oil = np.stack(masks) >= 3
        anchor = np.stack([scale(p.intensity) for p in group])
        cond = torch.as_tensor(q, device="cuda")[:, None].long()
        obs, dom = net.condition(F.pad(cond, (0, (-w) % 8, 0, (-h) % 8), mode="reflect"))
        mean = net.mode == "photo_mean"
        z, _ = contact_path.reverse(
            net, obs, dom, oil, anchor, rule, radius, steps, leak, mean=mean
        )
        for y, o, m, x, (v, d) in zip(masks, oil, q, anchor, z):
            wet = y.copy()
            wet[m == 4] = 1 + (d[m == 4] > 0).astype("u1")
            assert np.array_equal(y == 0, wet == 0)
            assert np.array_equal(o, wet >= 3) and np.array_equal(y[o], wet[o])
            if net.mask != "oil":
                assert np.array_equal(layout.body_faces(y), layout.body_faces(wet))
            if net.mask == "all":
                assert np.array_equal(y, wet)
            # All arms, including unconstrained ones, are assessed on the same tubes.
            n, idx = tube(o, 2)
            ids = idx[o]
            npix = np.bincount(ids, minlength=n)[1:]
            dev = np.bincount(ids, weights=(v[o] - x[o]).astype("f8"), minlength=n)[1:] / npix
            num, cc = cv2.connectedComponents(o.view("u1"), connectivity=4)
            owner = np.zeros(num, np.int32)
            owner[cc[o]] = ids
            mult = np.bincount(owner[1:], minlength=n)[1:]
            assert mult.min() > 0 and mult.sum() == num - 1
            traces.append(
                dict(
                    tubes=n - 1,
                    merged=int((mult > 1).sum()),
                    components=num - 1,
                    single=int((mult == 1).sum()),
                    area=int((idx > 0).sum()),
                    mae=float(abs(dev).mean()),
                    peak=float(abs(dev).max()),
                    pixel_mae=float(np.mean(np.abs(v[o] - x[o]))),
                )
            )
            out.append((v, wet))
    if rule.removesuffix("end") in ("terminal", "path", "orth", "hard", "clamp") and radius == 2:
        assert max(s["peak"] for s in traces) < 2.0e-5
    return out, traces


def generate(bank, args):
    hp = bank.options
    factor = float(hp.get("load", 2))
    beta = hp.get("power", 0.5)
    radius = hp.get("radius", 2)
    steps = hp.get("extension", 12)
    leak = hp.get("leak", 0.25)
    rule = "path"
    mode = "photo"
    mask = "rim"
    fixed = False
    for value in args:
        if value.removesuffix("end") in (
            "open",
            "terminal",
            "clamp",
            "point",
            "global",
            "path",
            "hard",
            "orth",
        ):
            rule = value
        elif value in ("oil", "all"):
            mask = value
        elif value == "mean":
            mode = "photo_mean"
        elif value == "static":
            fixed = True
        elif value.startswith("x"):
            factor = float(value[1:])
        elif value.startswith("b"):
            beta = float(value[1:])
        elif value.startswith("r"):
            radius = int(value[1:])
        elif value.startswith("n"):
            steps = int(value[1:])
        else:
            raise ValueError(value)
    if fixed:
        from types import SimpleNamespace

        rows = views(bank.support, bank.n)
        panels = [SimpleNamespace(labels=v.y, intensity=v.x) for v in rows]
        source = dict(originals=[v.key for v in rows])
    else:
        panels, source = bank.recompose(factor, beta)
    gen = f"ctx_{mode}_{mask}"
    net = bank.renderer(
        gen,
        lambda: context.Context(
            bank.real,
            bank.seed,
            mode,
            mask,
            steps=hp.get("joint_steps", 1500),
            reverse=hp.get("joint_reverse", 20),
        ),
    )
    out, traces = paint(net, panels, bank.scale, bank.seed, rule, radius, steps, leak)
    return Batch(
        out,
        record=dict(
            **source,
            rule=rule,
            signal=mode,
            mask=mask,
            radius=radius,
            extension=steps,
            leak=leak,
            generator=bank.generators[gen],
            tube_info=traces,
        ),
    )
