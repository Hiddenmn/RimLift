"""A CT-level constraint along a velocity DDIM trajectory.

Each template provides a binary oil mask, observed contact phases and one CT
level per connected two-step tube. All intensity differences in each tube
are left to the denoiser. The known levels are imposed on the rotating path,
not pasted pixels. This is an oblique projection, not a probabilistic
claim about the exact posterior.
"""

from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F
import bridge


class Lift:
    """Compute mean sampling A, and a local right inverse E with AE=I."""

    def __init__(self, oil, device="cpu", radius=2, steps=12, leak=0.25, kind="tube"):
        if kind not in ("tube", "global", "point", "orth"):
            raise ValueError(kind)
        if len(oil.shape) != 3 or steps < 0 or leak < 0:
            raise ValueError("shape or extension")
        self.shape = tuple(oil.shape)
        self.leak = leak
        self.steps = steps
        self.kind = kind
        codes = np.zeros_like(oil, dtype=np.int32)
        offset = 0
        for i, mask in enumerate(oil):
            if kind == "global":
                num, labels = 2, np.ones_like(mask, dtype=np.int32)
            else:
                num, labels = bridge.tube(mask, radius)
            codes[i] = np.where(labels == 0, 0, offset + labels)
            offset += num - 1
        pos = np.flatnonzero(oil)
        idx = codes.ravel()[pos]
        sizes = np.bincount(idx, minlength=offset + 1)
        if sizes[0] or offset == 0 or not np.all(sizes[1:] > 0):
            raise ValueError("missing oil observations")
        self.region = torch.as_tensor(
            np.where(oil, codes, 0) if kind == "orth" else codes, device=device
        )
        self.fixed = self.region != 0
        self.sites = torch.as_tensor(
            pos[idx.argsort(kind="stable")], device=device, dtype=torch.int64
        )
        self.stop = torch.as_tensor(sizes.cumsum(), device=device, dtype=torch.int64)
        self.counts = self.stop.diff()
        self.n = offset

    def sample(self, a):
        # A deterministic segmented sum even for variable oil areas.
        t = a.reshape(-1).index_select(0, self.sites).cumsum(0, dtype=torch.float64)
        u = torch.cat([t.new_zeros(1), t]).index_select(0, self.stop)
        return (u.diff() / self.counts).float()

    def extend(self, u):
        v = torch.cat([u.new_zeros(1), u]).index_select(0, self.region.flatten()).view(self.shape)
        if self.kind == "global":
            return v
        a = v
        if self.kind in ("point", "orth"):
            return v
        for _ in range(self.steps):
            p = F.pad(a, (1, 1, 1, 1), mode="replicate")
            y = (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:]) / (
                4 + self.leak
            )
            a = torch.where(self.fixed, v, y)
        return a

    def impose(self, x, b):
        return x + self.extend(b - self.sample(x))


class Rotation:
    """Set only the expected CT level of the oil in each tube."""

    def __init__(self, oil, original, noise, rule="path", radius=2, steps=12, leak=0.25):
        self.terminal = rule == "terminal" or rule.endswith("end")
        rule = rule.removesuffix("end")
        self.rule = rule
        if rule == "open":
            return
        x = torch.as_tensor(original, device=noise.device, dtype=torch.float32)
        if x.shape != noise.shape or noise.shape != oil.shape:
            raise ValueError("anchor shape")
        if rule == "clamp":
            self.oil = torch.as_tensor(oil, device=noise.device)
            self.b = x
            self.eps = noise.clone()
            return
        if rule not in ("path", "terminal", "global", "point", "hard", "orth"):
            raise ValueError(rule)
        self.op = Lift(
            oil,
            noise.device,
            0 if rule == "point" else radius,
            0 if rule == "hard" else steps,
            leak,
            rule if rule in ("global", "point", "orth") else "tube",
        )
        self.b = self.op.sample(x)
        self.eps = self.op.sample(noise)

    def delta(self, image, angle):
        if self.rule == "open" or (self.terminal and angle != 0):
            return None
        target = math.cos(angle) * self.b + math.sin(angle) * self.eps
        if self.rule == "clamp":
            return torch.where(self.oil, target - image, 0.0)
        return self.op.extend(target - self.op.sample(image))

    def discrepancy(self, image):
        if self.rule == "open":
            return None
        if self.rule == "clamp":
            return (self.b - image)[self.oil].abs().max()
        return (self.op.sample(image) - self.b).abs().max()


@torch.inference_mode()
def reverse(
    net, cond, domain, oil, original, rule="path", radius=2, steps=12, leak=0.25, mean=False
):
    """cond and domain are padded; the mean on the native grid excludes padding."""
    _, h, w = oil.shape
    pad = 0, domain.size(3) - w, 0, domain.size(2) - h
    z = torch.randn_like(domain) * domain
    n = 1 if mean else net.reverse
    if mean:
        z.zero_()
    path = Rotation(oil, original, z[:, 0, :h, :w], rule, radius, steps, leak)
    ds = 0.5 * math.pi / n
    for k in range(n, 0, -1):
        a, b = math.cos(ds * k), math.sin(ds * k)
        cs = z.new_full((1, 1, 1, 1), a)
        sn = z.new_full((1, 1, 1, 1), b)
        v = net.predict(z, cond, cs, sn)
        z = domain * (math.cos(ds) * z - math.sin(ds) * v)
        correction = path.delta(z[:, 0, :h, :w], ds * (k - 1))
        if correction is not None:
            if any(pad):
                correction = F.pad(correction, pad, mode="reflect")
            z[:, 0].add_(correction)
    z = z[:, :, :h, :w].contiguous()
    if not torch.isfinite(z).all():
        raise FloatingPointError("nonfinite sample")
    error = path.discrepancy(z[:, 0])
    if error is not None and error > 2.0e-5:
        raise ArithmeticError("missed target level")
    return z.cpu().numpy(), float(error) if error is not None else None


def tests(device="cpu"):
    rng = np.random.default_rng(145)
    torch.set_num_threads(2)
    for p in [0.003, 0.09, 0.70]:
        oil = rng.random((3, 73, 94)) < p
        z, a, t = rng.standard_normal((3, *oil.shape), dtype="f4")
        u = torch.as_tensor(z, device=device)
        v = torch.as_tensor(a, device=device)
        op = Lift(oil, device)
        u1 = op.impose(u, op.sample(v))
        assert torch.max(abs(op.sample(v) - op.sample(u1))) < 1.0e-6
        assert torch.max(abs(op.impose(u1, op.sample(v)) - u1)) < 1.0e-6
        compare = np.stack(
            [bridge.align(x, y, q.astype("u1") * 3, steps=op.steps) for x, y, q in zip(z, a, oil)]
        )
        np.testing.assert_allclose(u1.cpu().numpy(), compare, atol=1.0e-6)
        rotation = Rotation(oil, a, u)
        for theta in np.linspace(math.pi / 2, 0, 21):
            probe = torch.as_tensor(t, device=device)
            step = rotation.delta(probe, theta)
            expected = math.cos(theta) * op.sample(v) + math.sin(theta) * op.sample(u)
            assert torch.max(abs(op.sample(probe + step) - expected)) < 1.0e-6
            for d in (1, 2):
                mask = op.fixed.narrow(d, 1, step.size(d) - 1) & op.fixed.narrow(
                    d, 0, step.size(d) - 1
                )
                assert not step.diff(dim=d)[mask].any()
        ortho = Lift(oil, device, kind="orth")
        orth_step = ortho.extend(ortho.sample(v - u))
        assert torch.equal(op.sample(u), ortho.sample(u))
        assert not orth_step[~torch.as_tensor(oil, device=device)].any()
        assert orth_step.norm() <= (u1 - u).norm() + 1.0e-6
        for action in (
            "hard",
            "global",
            "point",
            "clamp",
            "terminal",
            "orth",
            "orthend",
            "hardend",
            "globalend",
            "clampend",
        ):
            rotation = Rotation(oil, a, u, rule=action)
            if action == "terminal" or action.endswith("end"):
                assert rotation.delta(u, 0.1) is None
            assert rotation.discrepancy(u + rotation.delta(u, 0.0)) < 1.0e-6
    print("Mean sampling, right inverse, DDIM path, contact invariance and controls OK:", device)


if __name__ == "__main__":
    tests()
