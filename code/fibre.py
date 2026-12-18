"""A diffusion on a contact-preserving lift plus the zero-mean subspace.

The square root for a partial group is I - 11'/(n+sqrt(n(n-m))).
It samples the exact crop marginal without treating a crop as a component.
"""

from __future__ import annotations
import math
from types import SimpleNamespace
import numpy as np
from numba import njit
import torch
from torch.nn import functional as F
import cv2
import network, context, bridge, contact_path, learner
from supply import Batch


@njit
def marginal(noise, tape, ids, sizes, local=False):
    """Independent crops. ids is the packed image-sized, oil-only group map."""
    sums = np.zeros(len(sizes), np.float64)
    obs = np.zeros(len(sizes), np.int32)
    delta = np.zeros(len(sizes), np.float64)
    active = np.empty(len(sizes), np.int32)
    p = noise.shape[-1]
    for t in range(tape.shape[0]):
        for j in range(tape.shape[2]):
            o = tape[t, 0, j]
            a = tape[t, 1, j]
            b = tape[t, 2, j]
            count = 0
            for r in range(p):
                for s in range(p):
                    k = ids[o + a * r + b * s]
                    if k != 0:
                        if obs[k] == 0:
                            active[count] = k
                            count += 1
                        obs[k] += 1
                        sums[k] += noise[t, j, r, s]
            for c in range(count):
                k = active[c]
                m = obs[k]
                # For the local-centring comparison only, replace the size of
                # the complete group by the number visible in the crop.
                n = m if local else sizes[k]
                assert 1 <= m <= n
                delta[k] = sums[k] / (n + math.sqrt(n * (n - m)))
            for r in range(p):
                for s in range(p):
                    k = ids[o + a * r + b * s]
                    if k != 0:
                        noise[t, j, r, s] -= delta[k]
            for c in range(count):
                k = active[c]
                sums[k] = 0.0
                obs[k] = 0


def tape_noise(ids, tape, dim, seed, local=False):
    code = tape.cpu().numpy()
    counts = np.bincount(ids).astype("i8")
    out = torch.empty(
        (tape.shape[0], tape.shape[2], dim, dim), dtype=torch.float32, device=tape.device
    )
    rng = np.random.default_rng(seed + 83513)
    for a in range(0, len(tape), 160):
        part = code[a : a + 160]
        draw = rng.standard_normal((len(part), tape.shape[2], dim, dim), dtype="f4")
        marginal(draw, part, ids, counts, local)
        out[a : a + len(part)].copy_(torch.from_numpy(draw))
    return out


def coordinates(oil, x, radius=2, steps=12, orth=False):
    n, idx = bridge.tube(oil, radius)
    b = bridge.offset(x[oil].astype("f8"), oil, idx, n).astype("f4")
    lab = np.where(oil, idx, 0)
    carrier = b[lab] if orth else bridge.extend(idx != 0, b[idx], steps=steps)
    return carrier, lab, n - 1


class Fibre(context.Context):
    def __init__(
        self,
        real,
        seed,
        mask="rim",
        steps=1500,
        reverse=20,
        radius=2,
        extension=12,
        variant="tube",
        mean=False,
        blind=False,
    ):
        super().__init__(real, seed, "photo", mask, steps=steps, reverse=reverse)
        self.radius = radius
        self.sweeps = extension
        self.variant = variant
        self.mean = mean
        self.blind = blind
        torch.manual_seed(seed + 28348)
        self.net = network.RenderNet(11, 2).to("cuda", memory_format=torch.channels_last)

    def fit(self):
        data = []
        loc = []
        dist = []
        ids = []
        fields = []
        top = 0
        for x, y in self.real:
            oil = y >= 3
            u, l, n = coordinates(oil, x, self.radius, self.sweeps, self.variant == "orth")
            data.append((x - u, context.observed(y, self.mask)))
            dist.append(context.distance(y).ravel())
            loc.append(np.flatnonzero(oil.ravel()))
            ids.append(np.where(oil, l + top, 0).ravel())
            top += n
            fields.append(u.ravel())
        m = self.bs
        crop = learner.Crops(data, m, self.dim)
        crop.sites = loc
        dists = torch.as_tensor(np.concatenate(dist), device="cuda")
        level = torch.as_tensor(np.concatenate(fields), device="cuda")
        tape = crop.schedule(self.seed + 54346, self.steps, len(data), "only")
        sel = torch.empty_like(tape[0])
        if not self.mean:
            noise = tape_noise(np.concatenate(ids), tape, self.dim, self.seed)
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
            cond, active = self.condition(q)
            cond = torch.cat((cond, torch.zeros_like(lift) if self.blind else lift), 1)
            signal = torch.cat((x, d), 1) * active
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
                eps = torch.cat((current[:, None], torch.randn_like(d)), 1) * active
                z = c * signal + s * eps
                goal = c * eps - s * signal
            v = self.predict(z, cond, c, s)
            return ((v - goal).square() * active).sum() / active.sum()

        curve = learner.training_loop(self.net, forward, feed, self.steps, 0.0017, 1.0e-4)
        self.net.eval()
        return curve

    @torch.inference_mode()
    def decode(self, q, oil, anchor, variant, violation=False):
        _, h, w = oil.shape
        op = contact_path.Lift(oil, "cuda", self.radius, self.sweeps, kind=variant)
        z0 = torch.as_tensor(anchor, device="cuda")
        b = op.sample(z0)
        lev = op.extend(b)
        lab = torch.as_tensor(q, device="cuda")[:, None].long()
        cond, active = self.condition(lab)
        cond = torch.cat((cond, torch.zeros_like(lev[:, None]) if self.blind else lev[:, None]), 1)
        # The orthogonal projector gives an isotropic Gaussian in ker A.
        orth = contact_path.Lift(oil, "cuda", self.radius, kind="orth")
        z = torch.randn_like(active) * active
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
            if not violation:
                z[:, 0] -= op.extend(op.sample(z[:, 0]))
        z[:, 0] += lev
        if not torch.isfinite(z).all():
            raise FloatingPointError("sample")
        if not violation:
            assert torch.max(torch.abs(op.sample(z[:, 0]) - b)) < 2.0e-5
        return z.cpu().numpy()


def generate(bank, args):
    import layout

    hp = bank.options
    factor = float(hp.get("load", 2))
    beta = hp.get("power", 0.5)
    radius = hp.get("radius", 2)
    sweeps = hp.get("extension", 12)
    opt = set(args)
    mean = "mean" in opt
    mask = "oil" if "oil" in opt else "all" if "all" in opt else "rim"
    variant = "orth" if "orth" in opt else "tube"
    for value in args:
        if value.startswith("x"):
            factor = float(value[1:])
        elif value.startswith("b") and value != "blind":
            beta = float(value[1:])
        elif value.startswith("r"):
            radius = int(value[1:])
        elif value.startswith("n"):
            sweeps = int(value[1:])
        elif value not in ("mean", "oil", "all", "static", "blind", "orth", "drift"):
            raise ValueError(value)
    if "static" in opt:
        from supply import views

        rows = views(bank.support, bank.n)
        panels = [SimpleNamespace(labels=v.y, intensity=v.x) for v in rows]
        source = dict(originals=[r.key for r in rows])
    else:
        panels, source = bank.recompose(factor, beta)
    blind = "blind" in opt
    netkey = f"fiber_{mask}_{variant}_{radius}_{sweeps}_{int(mean)}_{int(blind)}"
    net = bank.renderer(
        netkey,
        lambda: Fibre(
            bank.real,
            bank.seed,
            mask,
            hp.get("joint_steps", 1500),
            hp.get("joint_reverse", 20),
            radius,
            sweeps,
            variant,
            mean,
            blind,
        ),
    )
    torch.manual_seed(88121 + bank.seed)
    out = []
    traces = []
    for i in range(0, len(panels), 2):
        group = panels[i : i + 2]
        masks = [p.labels for p in group]
        q = np.stack([context.observed(v, mask) for v in masks])
        oil = np.stack(masks) >= 3
        anchor = np.stack([bank.scale(p.intensity) for p in group])
        z = net.decode(q, oil, anchor, variant, "drift" in opt)
        for y, o, m, x, (v, d) in zip(masks, oil, q, anchor, z):
            wet = y.copy()
            wet[m == 4] = 1 + (d[m == 4] > 0).astype("u1")
            assert np.array_equal(y == 0, wet == 0)
            assert np.array_equal(o, wet >= 3) and np.array_equal(y[o], wet[o])
            if mask != "oil":
                assert np.array_equal(layout.body_faces(y), layout.body_faces(wet))
            if mask == "all":
                assert np.array_equal(y, wet)
            n, idx = bridge.tube(o, radius)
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
    return Batch(
        out,
        record=dict(
            **source,
            rule="residual" if "drift" not in opt else "drift",
            signal=variant,
            mask=mask,
            radius=radius,
            extension=sweeps,
            generator=bank.generators[netkey],
            tube_info=traces,
        ),
    )


def validate():
    rng = np.random.default_rng(43)
    for n in (1, 2, 3, 5, 24, 512, 1500):
        for m in set((1, n, min(5, n), max(n // 3, 1))):
            root = np.identity(m) - np.ones((m, m)) / (n + math.sqrt(n * (n - m)))
            if m <= 24:
                np.testing.assert_allclose(root @ root, np.eye(m) - np.ones((m, m)) / n, atol=2e-13)

        ids = np.zeros((52, 52), np.int32)
        ids.ravel()[rng.choice(ids.size, n, replace=False)] = 1
        tape = np.array([[[0, 21], [52, 1], [1, 52]]], np.int32)
        noise = rng.standard_normal((1, 2, 27, 27), dtype="f4")
        z = noise.copy()
        marginal(z, tape, ids.ravel(), np.bincount(ids.ravel()))
        local = noise.copy()
        marginal(local, tape, ids.ravel(), np.bincount(ids.ravel()), True)
        for index in range(2):
            o, a, b = tape[0, :, index]
            sl = ids.ravel()[o + a * np.arange(27)[:, None] + b * np.arange(27)[None, :]] > 0
            m = int(sl.sum())
            truth = noise[0, index].copy()
            if m:
                truth[sl] -= truth[sl].astype("f8").sum() / (n + math.sqrt(n * (n - m)))
            np.testing.assert_allclose(z[0, index], truth, atol=1e-6)
            if m:
                assert abs(local[0, index][sl].astype("f8").mean()) < 1e-6
    print("Gaussian root tests passed")


if __name__ == "__main__":
    validate()
