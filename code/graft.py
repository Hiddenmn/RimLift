"""Generate only where oil moved or disappeared.

The fixed record of a recomposed plane consists of oil-group means and the CT
samples on the undisturbed part of the host. The noise in the second set has
zero variance. The two-step band still receives a single level per group.
"""

from __future__ import annotations
import math
import cv2
import numpy as np
import torch
from torch.nn import functional as F
import network, context, bridge, fibre, contact_path, learner, layout
from supply import Batch


def district(oil, old, width):
    if width < 2:
        raise ValueError("width must include each two-step band")
    return cv2.dilate((oil | old).view("u1"), layout.CROSS, iterations=width).view(bool)


def prepare(x, y, old, width, variant, mask="rim", sweeps=12):
    oil = y >= 3
    far = ~district(oil, old, width)
    fields = context.observed(y, mask)
    fields[far] = y[far]
    fixed = far
    z = np.where(far, x, 0.0)
    n, idx = bridge.tube(oil, 2)
    lab = np.zeros_like(idx)
    if variant in ("tube", "orth"):
        b = bridge.offset(x[oil].astype("f8"), oil, idx, n).astype("f4")
        lab = np.where(oil, idx, 0)
        band = (idx > 0) if variant == "tube" else oil
        z[band] = b[idx[band]]
        hold = fixed | band
    elif variant == "pixel":
        foreground = cv2.dilate(oil.view("u1"), layout.CROSS).view(bool)
        if mask != "rim":
            raise ValueError("pixel control uses rim")
        z[foreground] = x[foreground]
        hold = fixed = fixed | foreground
    elif variant == "free":
        hold = fixed
    else:
        raise ValueError(variant)
    u = bridge.extend(hold, z, steps=0 if variant == "orth" else sweeps)
    assert np.array_equal(x[fixed], u[fixed])
    return u, lab, n - 1, fields, ~fixed


class Graft(context.Context):
    def __init__(
        self,
        real,
        seed,
        width=8,
        variant="tube",
        mean=False,
        mask="rim",
        steps=1500,
        reverse=20,
        sweeps=12,
        centre_crop=False,
    ):
        super().__init__(real, seed, "photo", mask, steps=steps, reverse=reverse)
        self.width = width
        self.sweeps = sweeps
        self.variant = variant
        self.mean = mean
        self.centre_crop = centre_crop
        torch.manual_seed(seed + 28348)
        self.net = network.RenderNet(12, 2).to("cuda", memory_format=torch.channels_last)

    def unpack(self, q, u, area):
        v, both = self.condition(q)
        f = area.float()
        return torch.cat((v, u, f), 1), torch.cat((f, both[:, 1:]), 1)

    def prepare(self, x, y, old):
        return prepare(x, y, old, self.width, self.variant, self.mask, self.sweeps)

    def fit(self):
        data = []
        loc = []
        dist = []
        ids = []
        fields = []
        active = []
        top = 0
        for x, y in self.real:
            oil = y >= 3
            # A half-turn supplies extra oil-free sites to train removal.
            u, l, n, q, w = self.prepare(x, y, oil[::-1, ::-1])
            data.append((x - u, q))
            dist.append(context.distance(y).ravel())
            loc.append(np.flatnonzero(oil.ravel()))
            ids.append(np.where(oil & (l != 0), l + top, 0).ravel())
            top += n
            fields.append(u.ravel())
            active.append(w.ravel())
        m = self.bs
        crop = learner.Crops(data, m, self.dim)
        crop.sites = loc
        dists = torch.as_tensor(np.concatenate(dist), device="cuda")
        level = torch.as_tensor(np.concatenate(fields), device="cuda")
        edit = torch.as_tensor(np.concatenate(active), device="cuda")
        tape = crop.schedule(self.seed + 54346, self.steps, len(data), "only")
        sel = torch.empty_like(tape[0])
        if not self.mean:
            noise = fibre.tape_noise(
                np.concatenate(ids), tape, self.dim, self.seed, self.centre_crop
            )
            current = torch.empty_like(noise[0])

        def feed(i):
            sel.copy_(tape[i])
            if not self.mean:
                current.copy_(noise[i])

        def forward():
            x, q = crop.get(sel)
            o, a, b = sel[:, :, None, None].unbind()
            idx = (o + a * crop.sy + b * crop.sx).ravel()
            d = dists.index_select(0, idx).view_as(x)
            lift = level.index_select(0, idx).view_as(x)
            w = edit.index_select(0, idx).view_as(x)
            cond, region = self.unpack(q, lift, w)
            signal = torch.cat((x, d), 1) * region
            if self.mean:
                c = torch.zeros(m, 1, 1, 1, device="cuda")
                s = torch.ones_like(c)
                z = torch.zeros_like(signal)
                goal = -signal
            else:
                angle = (torch.arange(m, device="cuda") + torch.rand(m, device="cuda")) * (
                    math.pi / (2 * m)
                )
                c = angle.cos()[:, None, None, None]
                s = angle.sin()[:, None, None, None]
                eps = torch.cat((current[:, None], torch.randn_like(d)), 1) * region
                z = c * signal + s * eps
                goal = c * eps - s * signal
            v = self.predict(z, cond, c, s)
            return ((v - goal).square() * region).sum() / region.sum().clamp(min=1)

        curve = learner.training_loop(self.net, forward, feed, self.steps, 0.0017, 1.0e-4)
        self.net.eval()
        return curve

    @torch.inference_mode()
    def decode(self, q, oil, u, editable, enforce="each"):
        if enforce not in ("each", "last", "drift"):
            raise ValueError(enforce)
        _, h, w = oil.shape
        keep = self.variant in ("tube", "orth")
        if keep:
            op = contact_path.Lift(oil, "cuda", 2, self.sweeps, kind=self.variant)
            if self.variant == "tube":
                # The bedrock outside the edit is a second Dirichlet boundary.
                op.fixed |= torch.as_tensor(~editable, device="cuda")
        lev = torch.as_tensor(u, device="cuda")
        lab = torch.as_tensor(q, device="cuda")[:, None].long()
        area = torch.as_tensor(editable, device="cuda")[:, None]
        cond, active = self.unpack(lab, lev[:, None], area)
        z = torch.randn_like(active) * active
        if keep:
            orth = contact_path.Lift(oil, "cuda", 2, kind="orth")
            z[:, 0] -= orth.extend(orth.sample(z[:, 0]))
        pad = (0, (-w) % 8, 0, (-h) % 8)
        if any(pad):
            cond = F.pad(cond, pad, mode="reflect")
        if self.mean:
            z.zero_()
        it = 1 if self.mean else self.reverse
        da = 0.5 * math.pi / it
        for k in range(it, 0, -1):
            c, s = (z.new_full((1, 1, 1, 1), a) for a in (math.cos(da * k), math.sin(da * k)))
            pert = F.pad(z, pad, mode="reflect") if any(pad) else z
            pred = self.predict(pert, cond, c, s)[:, :, :h, :w]
            z = active * (math.cos(da) * z - math.sin(da) * pred)
            if keep and (enforce == "each" or (enforce == "last" and k == 1)):
                z[:, 0] -= op.extend(op.sample(z[:, 0]))
        z[:, 0] += lev
        if not torch.isfinite(z).all():
            raise FloatingPointError("sample")
        return z.cpu().numpy()


def postprocess(v, anchor, oil, editable, sweeps=12):
    """End-only control on the sample of the unconstrained local generator."""
    n, idx = bridge.tube(oil, 2)
    dev = anchor[oil].astype("f8") - v[oil]
    shift = bridge.offset(dev, oil, idx, n).astype("f4")
    assert np.all(editable[idx > 0])
    u = bridge.extend((idx > 0) | ~editable, shift[idx], steps=sweeps)
    return v + u


def generate(bank, args):
    hp = bank.options
    factor = float(hp.get("load", 2))
    beta = hp.get("power", 0.5)
    width = 8
    variant = "tube"
    sweeps = hp.get("extension", 12)
    mask = "rim"
    mean = False
    enforce = "each"
    for value in args:
        if value.startswith("x"):
            factor = float(value[1:])
        elif value.startswith("b"):
            beta = float(value[1:])
        elif value.startswith("w"):
            width = int(value[1:])
        elif value.startswith("n"):
            sweeps = int(value[1:])
        elif value in ("tube", "orth", "free", "pixel"):
            variant = value
        elif value == "post":
            variant = "free"
        elif value == "mean":
            mean = True
        elif value in ("oil", "all"):
            mask = value
        elif value in ("last", "drift"):
            enforce = value
        elif value in ("static", "crop"):
            continue
        else:
            raise ValueError(value)
    if "static" in args:
        from types import SimpleNamespace
        from supply import views

        rows = views(bank.support, bank.n)
        panels = [SimpleNamespace(labels=r.y, intensity=r.x, base=(r.x, r.y)) for r in rows]
        source = dict(originals=[r.key for r in rows])
    else:
        panels, source = bank.recompose(factor, beta)
    centre_crop = "crop" in args
    netkey = f"graft_{mask}_{variant}_{width}_{sweeps}_{int(mean)}"
    if centre_crop:
        netkey += "_crop"
    net = bank.renderer(
        netkey,
        lambda: Graft(
            bank.real,
            bank.seed,
            width,
            variant,
            mean,
            mask,
            hp.get("joint_steps", 1500),
            hp.get("joint_reverse", 20),
            sweeps,
            centre_crop,
        ),
    )
    torch.manual_seed(88121 + bank.seed)
    out = []
    traces = []
    for i in range(0, len(panels), 2):
        group = panels[i : i + 2]
        masks = [p.labels for p in group]
        oil = np.stack(masks) >= 3
        old = [p.base[1] >= 3 for p in group]
        anchor = np.stack([bank.scale(p.intensity) for p in group])
        pre = [net.prepare(x, y, a) for x, y, a in zip(anchor, masks, old)]
        q = np.stack([p[3] for p in pre])
        active = np.stack([p[4] for p in pre])
        z = net.decode(q, oil, np.stack([p[0] for p in pre]), active, enforce)
        for y, o, m, x, a, w, (v, d), p in zip(masks, oil, q, anchor, old, active, z, group):
            if "post" in args:
                v = postprocess(v, x, o, w, sweeps)
            wet = y.copy()
            wet[m == 4] = 1 + (d[m == 4] > 0).astype("u1")
            assert np.array_equal(y == 0, wet == 0)
            assert np.array_equal(o, wet >= 3) and np.array_equal(y[o], wet[o])
            if mask != "oil":
                assert np.array_equal(layout.body_faces(y), layout.body_faces(wet))
            if mask == "all":
                assert np.array_equal(y, wet)
            assert np.array_equal(x[~w], v[~w]) and np.array_equal(y[~w], wet[~w])
            far = ~district(o, a, width)
            assert np.array_equal(v[far], bank.scale(p.base[0])[far])
            n, idx = bridge.tube(o, 2)
            ids = idx[o]
            npix = np.bincount(ids, minlength=n)[1:]
            dev = np.bincount(ids, weights=(v[o] - x[o]).astype("f8"), minlength=n)[1:] / npix
            num, cc = cv2.connectedComponents(o.view("u1"), connectivity=4)
            owner = np.zeros(num, np.int32)
            owner[cc[o]] = ids
            mult = np.bincount(owner[1:], minlength=n)[1:]
            assert mult.min() > 0 and mult.sum() == num - 1
            if (variant != "free" or "post" in args) and enforce != "drift":
                assert np.max(abs(dev)) < 2e-5
            traces.append(
                dict(
                    tubes=n - 1,
                    merged=int((mult > 1).sum()),
                    components=num - 1,
                    single=int((mult == 1).sum()),
                    area=int((idx > 0).sum()),
                    editable=int(w.sum()),
                    far=int(far.sum()),
                    mae=float(abs(dev).mean()),
                    peak=float(abs(dev).max()),
                    pixel_mae=float(np.mean(np.abs(v[o] - x[o]))),
                )
            )
            out.append((v, wet))
    return Batch(
        out,
        record=dict(
            **source,
            rule="local" if enforce != "drift" else "drift",
            path=enforce,
            centre_crop=centre_crop,
            signal="post" if "post" in args else variant,
            mask=mask,
            radius=2,
            extension=sweeps,
            width=width,
            generator=bank.generators[netkey],
            tube_info=traces,
        ),
    )
