"""Release-independent implementations of two generative comparison designs.

1. Joint continuous diffusion of CT and three signed bits of the class ID
   (the bit pairing idea of SatSynth, Toker et al., CVPR 2024, Sec. 4.2-4.3).
2. Enrich rare types in crops for a semantic mask generator; pass the resulting
   masks to a second trained mask-to-CT generator (the sequential design of
   Kazemi and Esmaeili, Neural Computing and Applications, 2025).

Both adaptations get the scanner field of view. Neither gets any location of
oil or other material at generation. Compact shared U-Net width, noise law
and optimiser. The two-step control is allowed two full training budgets.
"""

from __future__ import annotations
import math
import torch
from torch.nn import functional as F
import numpy as np
import learner, network


def bits(y):
    return torch.cat([((y >> j) & 1).float() * 2.0 - 1.0 for j in range(3)], 1)


def unpack(b):
    return sum((q > 0).long() * (1 << i) for i, q in enumerate(b.chunk(3, 1)))


class Joint(network.Model):
    def __init__(self, real, seed, mode, steps=1600, reverse=24):
        assert mode in ("bits", "sequence")
        self.mode = mode
        self.real = real
        self.seed = seed
        self.steps = steps
        self.reverse = reverse
        self.bs = 8
        self.dim = 96
        self.nc = 4 if mode == "bits" else 8
        self.eye = torch.eye(8, device="cuda")
        torch.manual_seed(seed + 620713)
        self.net = network.RenderNet(self.nc + 3, self.nc).to(
            "cuda", memory_format=torch.channels_last
        )

    def encode(self, x, y):
        if self.mode == "bits":
            return torch.cat((x, bits(y)), 1)
        n, _, h, w = y.shape
        onehot = self.eye.index_select(0, y.flatten()).view(n, h, w, 8).permute(0, 3, 1, 2)
        return 2.0 * onehot - 1.0

    def fit(self):
        m = self.bs
        obs = learner.Crops(self.real, m, self.dim)
        if self.mode == "sequence":
            # Half the proposals use an anchor. Within this half give every
            # present subtype an equal share of the anchor pool in its image.
            r = np.random.default_rng(503411 + self.seed)
            for i, (_, y) in enumerate(self.real):
                ids = [np.flatnonzero(y.ravel() == j) for j in range(3, 8)]
                if any(map(len, ids)):
                    obs.sites[i] = np.concatenate([r.choice(v, 8192) for v in ids if len(v)])
        tape = obs.schedule(self.seed + 54346, self.steps, len(self.real), "only")
        sel = torch.empty_like(tape[0])

        def feed(j):
            sel.copy_(tape[j])

        def forward():
            x, y = obs.get(sel)
            tag = (y > 0).float()
            clean = self.encode(x, y)
            t = (torch.arange(m, device="cuda") + torch.rand(m, device="cuda")) * (
                math.pi / (2 * m)
            )
            c = t.cos()[:, None, None, None]
            s = t.sin()[:, None, None, None]
            eps = torch.randn_like(clean)
            noisy = c * clean + s * eps
            pred = self.predict(noisy, tag, c, s)
            return (pred - (c * eps - s * clean)).square().mean()

        history = learner.training_loop(self.net, forward, feed, self.steps, 0.0017, 1.0e-4)
        self.net.eval()
        return history

    @torch.inference_mode()
    def decode(self, fields):
        h, w = fields[0].shape
        q = torch.tensor(np.stack(fields), dtype=torch.float32, device="cuda")[:, None]
        q = F.pad(q, (0, (-w) % 8, 0, (-h) % 8), mode="reflect")
        z = torch.randn(len(q), self.nc, *q.shape[-2:], device="cuda")
        da = 0.5 * math.pi / self.reverse
        for j in range(self.reverse, 0, -1):
            c = torch.full((1, 1, 1, 1), math.cos(j * da), device="cuda")
            s = torch.full_like(c, math.sin(j * da))
            v = self.predict(z, q, c, s)
            z = math.cos(da) * z - math.sin(da) * v
        if not torch.isfinite(z).all():
            raise FloatingPointError("non-finite joint sampling state")
        if self.mode == "bits":
            x = z[:, :1].clamp(-4.0, 4.0)
            y = unpack(z[:, 1:])
            # Choose the most probable non-exterior code at a site in the field.
            # For a zero bit string this flips the least certain bit.
            alternative = 1 << z[:, 1:].argmax(1, keepdim=True)
            y = torch.where(y == 0, alternative, y)
        else:
            x = torch.zeros_like(q)
            y = z[:, 1:].argmax(1, keepdim=True) + 1
        y = torch.where(q > 0, y, 0)
        return list(
            zip(
                x[:, 0, :h, :w].contiguous().cpu().numpy(),
                y[:, 0, :h, :w].byte().contiguous().cpu().numpy(),
            )
        )

    def generate(self, real):
        torch.manual_seed(88121 + self.seed)
        out = []
        for j in range(0, len(real), 2):
            group = real[j : j + 2]
            pairs = self.decode([y > 0 for _, y in group])
            for (x, y), (u, v) in zip(group, pairs):
                assert np.array_equal(v == 0, y == 0)
                out.append((np.where(y == 0, x, u), v))
        return out


if __name__ == "__main__":
    a = torch.arange(8)[None, None, :, None]
    assert torch.equal(a, unpack(bits(a)))
    assert torch.equal(1 << torch.arange(3), torch.tensor([1, 2, 4]))
    print("Class encoding and bit weights OK")
