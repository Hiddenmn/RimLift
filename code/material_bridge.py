"""Material image + Haar residual control. Independent lightweight implementation.

A comparison with rendering a *complete* material map, on the same support,
with the same capacity class and step budget as the other generative arms.
The 2 x 2 orthonormal transform is invertible before cropping to the image.
"""

from __future__ import annotations
import cv2
import torch
from torch.nn import functional as F
import numpy as np
import learner, network
from supply import Batch, views


def haar(x):
    a, b, c, d = F.pixel_unshuffle(x, 2).chunk(4, dim=1)
    return torch.cat((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), 1) * 0.5


def back(z):
    a, b, c, d = z.chunk(4, dim=1)
    return F.pixel_shuffle(
        torch.cat((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), 1) * 0.5, 2
    )


def blur(y, mu):
    return cv2.GaussianBlur(mu[y.clip(max=3)], (7, 7), 1.0, borderType=cv2.BORDER_REFLECT_101)


def scales(real, mu):
    total = np.zeros(4)
    ns = 0
    for x, y in real:
        a = x - blur(y, mu)
        q = a[: 2 * (len(y) // 2), : 2 * (y.shape[1] // 2)]
        v = haar(torch.from_numpy(q)[None, None]).double()
        total += (v * v).sum((0, 2, 3)).numpy()
        ns += v.shape[2] * v.shape[3]
    return np.sqrt(total / ns).clip(0.01).astype("f4")


def levels(real):
    sums = np.zeros(4)
    pix = np.zeros(4)
    for x, y in real:
        key = y.clip(max=3).ravel()
        pix += np.bincount(key, minlength=4)
        sums += np.bincount(key, weights=x.ravel(), minlength=4)
    return (sums / np.maximum(pix, 1)).astype("f4")


class Material(network.Model):
    def __init__(self, real, weights, seed, steps, reverse):
        self.real = real
        self.mu = levels(real)
        self.steps = steps
        self.reverse = reverse
        self.seed = seed
        self.weights = weights
        self.eye = torch.eye(4, device="cuda")
        self.sigma = torch.tensor(scales(real, self.mu), device="cuda")[None, :, None, None]
        torch.manual_seed(seed + 28044)
        self.net = network.RenderNet(22, 4).to("cuda", memory_format=torch.channels_last)

    def condition(self, y):
        n, _, h, w = y.shape
        lab = (
            self.eye.index_select(0, y.flatten().clip(max=3))
            .reshape(n, h, w, 4)
            .permute(0, 3, 1, 2)
        )
        return F.pixel_unshuffle(lab, 2)

    def fit(self):
        m = 8
        small = [(x - blur(y, self.mu), y) for x, y in self.real]
        crop = learner.Crops(small, m, 96)
        tape = crop.schedule(self.seed + 54346, self.steps, len(small), "only")
        code = torch.empty_like(tape[0])

        def feed(i):
            code.copy_(tape[i])

        def forward():
            x, y = crop.get(code)
            truth = haar(x) / self.sigma
            w = F.avg_pool2d(self.weights.index_select(0, y.flatten()).view_as(x), 2)
            q = self.condition(y)
            a = torch.randint(1, 129, (m, 1, 1, 1), device="cuda") / 128.0
            c = (1.0 - a).sqrt()
            s = a.sqrt()
            eps = torch.randn_like(truth)
            z = c * (c * truth + s * eps)
            v = c * eps - s * truth
            est = self.predict(z, q, c, s)
            return (w * (v - est).square()).sum() / (4 * w.sum())

        out = learner.training_loop(self.net, forward, feed, self.steps, 0.0017, 1e-4)
        self.net.eval()
        return out

    @torch.inference_mode()
    def render(self, labels):
        y = torch.as_tensor(np.stack(labels), device="cuda")[:, None].long()
        h, w = y.shape[2:]
        base = torch.as_tensor(np.stack([blur(q, self.mu) for q in labels]), device="cuda")[:, None]
        pad = (0, (-w) % 8, 0, (-h) % 8)
        base = F.pad(base, pad, mode="reflect")
        classes = self.condition(F.pad(y, pad, mode="reflect"))
        z = torch.zeros_like(classes[:, :4])
        for k in range(self.reverse, 0, -1):
            u = k / self.reverse
            v = (k - 1) / self.reverse
            shape = (1, 1, 1, 1)
            est = self.predict(
                z, classes, z.new_full(shape, (1 - u) ** 0.5), z.new_full(shape, u**0.5)
            )
            img = (base + back((z - u**0.5 * est) * self.sigma)).clip(-4, 4)
            if k > 1:
                clean = haar(img - base) / self.sigma
                z = (
                    (v / u) * z
                    + (1.0 - v / u) * clean
                    + ((u - v) * v / u) ** 0.5 * torch.randn_like(clean)
                )
        return img[:, 0, :h, :w].contiguous().cpu().numpy()


def generate(bank, placed=False):
    if placed:
        ps, meta = bank.recompose(bank.options.get("load", 2), bank.options.get("power", 0.5))
        y = [p.labels for p in ps]
    else:
        sel = views(bank.support, bank.n)
        meta = dict(originals=[p.key for p in sel])
        y = [p.y for p in sel]
    net = bank.renderer(
        "material",
        lambda: Material(
            bank.real,
            learner.class_weights(bank.support),
            bank.seed,
            bank.options.get("guide_steps", 1500),
            bank.options.get("guide_reverse", 20),
        ),
    )
    torch.manual_seed(88121 + bank.seed)
    out = []
    for j in range(0, len(y), 2):
        group = y[j : j + 2]
        out.extend(zip(net.render(group), group, strict=True))
    return Batch(
        out,
        record=dict(
            **meta,
            mu=net.mu,
            sigma=net.sigma.flatten().cpu().numpy(),
            generator=bank.generators["material"],
        ),
    )


def validate():
    torch.set_num_threads(1)
    torch.manual_seed(558)
    x = torch.randn(2, 1, 104, 126)
    z = haar(x)
    torch.testing.assert_close(x, back(z), rtol=1.0e-6, atol=1.0e-6)
    torch.testing.assert_close(x.norm(), z.norm())
    eps = torch.randn_like(z)
    for u in np.linspace(0.02, 1, 50):
        c, s = np.sqrt(1 - u), np.sqrt(u)
        est = c * (c * z + s * eps) - s * (c * eps - s * z)
        torch.testing.assert_close(est, z, rtol=1.0e-6, atol=1.0e-6)
    print("Haar and bridge identities OK")


if __name__ == "__main__":
    validate()
