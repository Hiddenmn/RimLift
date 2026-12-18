"""Image-space, segmentation-guided diffusion comparator.

Konz et al., MICCAI 2024, Eq. 1: condition every reverse update by concatenation,
predict additive noise and use deterministic DDIM. This adaptation uses one-hot
complete masks, a compact equal-width network and a cosine schedule. No partial masks.
We also include the velocity-parameterised comparator used by other compact renderers.
"""

from __future__ import annotations
import math
import torch, numpy as np
from torch.nn import functional as F
import network, learner


class Guided(network.Model):
    def __init__(self, real, seed, nclass=8, parameter="eps", steps=1600, reverse=24):
        assert nclass in (4, 8) and parameter in ("eps", "v")
        torch.manual_seed(817204 + seed)
        self.nclass = nclass
        self.net = network.RenderNet(3 + nclass, 1).to("cuda", memory_format=torch.channels_last)
        self.parameter = parameter
        self.steps = steps
        self.reverse = reverse
        self.real = real
        self.bs = 8
        self.dim = 96
        self.seed = seed
        self.eye = torch.eye(nclass, device="cuda")
        self.angle = math.pi * 0.5 if parameter == "v" else math.acos(0.025)

    def mask(self, y):
        h, w = y.shape[-2:]
        v = y.reshape(-1).clamp_max(self.nclass - 1)
        return self.eye.index_select(0, v).view(-1, h, w, self.nclass).permute(0, 3, 1, 2)

    def fit(self):
        m = self.bs
        bank = learner.Crops(self.real, m, self.dim)
        tape = bank.schedule(self.seed + 54346, self.steps, len(self.real), "only")
        code = torch.empty_like(tape[0])

        def feed(i):
            code.copy_(tape[i])

        def forward():
            x, y = bank.get(code)
            cond = self.mask(y)
            angle = (torch.arange(m, device="cuda") + torch.rand(m, device="cuda")) * (
                self.angle / m
            )
            c = angle.cos().view(m, 1, 1, 1)
            s = angle.sin().view(m, 1, 1, 1)
            eps = torch.randn_like(x)
            z = x * c + eps * s
            truth = eps if self.parameter == "eps" else c * eps - s * x
            pred = self.predict(z, cond, c, s)
            return (pred - truth).square().mean()

        tr = learner.training_loop(self.net, forward, feed, self.steps, 0.0017, 1e-4)
        self.net.eval()
        return tr

    @torch.inference_mode()
    def draw(self, labels):
        h, w = labels[0].shape
        y = torch.as_tensor(np.stack(labels), device="cuda")[:, None].long()
        z = F.pad(y, (0, (-w) % 8, 0, (-h) % 8), mode="reflect")
        cond = self.mask(z)
        z = torch.randn_like(z, dtype=torch.float32)
        da = self.angle / self.reverse
        for i in range(self.reverse, 0, -1):
            c = torch.full((1, 1, 1, 1), math.cos(i * da), device="cuda")
            s = torch.full_like(c, math.sin(i * da))
            pred = self.predict(z, cond, c, s)
            if self.parameter == "eps":
                clean = ((z - pred * s) / c).clamp(-4, 4)
                z = math.cos((i - 1) * da) * clean + math.sin((i - 1) * da) * pred
            else:
                z = math.cos(da) * z - math.sin(da) * pred
        return z[:, :, :h, :w].clamp(-4, 4)[:, 0].cpu().numpy()


def sample(model, labels, seed):
    torch.manual_seed(88121 + seed)
    aux = []
    for j in range(0, len(labels), 2):
        a = labels[j : j + 2]
        imgs = model.draw(a)
        for v, b in zip(imgs, a):
            if not np.isfinite(v).all():
                raise ValueError("non-finite generation")
            aux.append((v, b))
    return aux
