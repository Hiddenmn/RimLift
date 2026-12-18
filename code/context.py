"""Joint prediction of a water distance field and an image score around oil.

The oil types are carried as labels. Only a binary oil mask is shown to the
denoiser. The exterior and the nearest non-oil neighbours are known too.
The reader does not see any of these conditioning arrays.
"""

from __future__ import annotations
import math
import torch
from torch.nn import functional as F
import cv2
import numpy as np
import network, learner, layout


def distance(y):
    water = (y == 2).astype(np.uint8)
    d = cv2.distanceTransform(water, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - water, cv2.DIST_L2, 5
    )
    return np.sign(d) * np.sqrt(np.minimum(np.abs(d), 8.0) / 5.0)


def observed(y, mask="rim"):
    result = np.minimum(y, 3)
    free = (y > 0) & (y < 3)
    if mask == "all":
        return result
    if mask == "rim":
        free &= cv2.dilate((y >= 3).view("u1"), layout.CROSS) == 0
    elif mask != "oil":
        raise ValueError(mask)
    result[free] = 4
    return result


class Context(network.Model):
    def __init__(self, real, seed, mode="photo", mask="rim", steps=1500, reverse=20):
        if mode not in ("photo", "photo_mean"):
            raise ValueError(mode)
        self.mode = mode
        self.mask = mask
        self.seed = seed
        self.bs = 8
        self.dim = 96
        self.steps = steps
        self.reverse = reverse
        self.real = real
        self.eye = torch.eye(5, device="cuda")
        torch.manual_seed(seed + 28348)
        self.net = network.RenderNet(10, 2).to("cuda", memory_format=torch.channels_last)

    def condition(self, q):
        n, _, h, w = q.shape
        cls = self.eye.index_select(0, q.reshape(-1)).view(n, h, w, 5).permute(0, 3, 1, 2)
        phi = F.avg_pool2d((q == 3).float(), 9, 1, 4, count_include_pad=False)
        free = (q == 4).float()
        return torch.cat((cls, phi), 1), torch.cat((torch.ones_like(free), free), 1)

    def fit(self):
        m = self.bs
        data = []
        distances = []
        locations = []
        for x, y in self.real:
            data.append((x, observed(y, self.mask)))
            d = distance(y)
            distances.append(d.ravel())
            locations.append(np.flatnonzero(y.ravel() >= 3))
        crops = learner.Crops(data, m, self.dim)
        crops.sites = locations
        dists = torch.as_tensor(np.concatenate(distances), device="cuda")
        tape = crops.schedule(self.seed + 54346, self.steps, len(data), "only")
        sel = torch.empty_like(tape[0])

        def feed(i):
            sel.copy_(tape[i])

        def forward():
            x, q = crops.get(sel)
            o, a, b = sel[:, :, None, None].unbind()
            idx = (o + a * crops.sy + b * crops.sx).ravel()
            d = dists.index_select(0, idx).view_as(x)
            cond, domain = self.condition(q)
            signal = torch.cat((x, d), 1) * domain
            if self.mode in ("mean", "photo_mean"):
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
                noise = torch.randn_like(signal) * domain
                z = c * signal + s * noise
                goal = c * noise - s * signal
            vel = self.predict(z, cond, c, s)
            return ((vel - goal).square() * domain).sum() / domain.sum()

        trace = learner.training_loop(self.net, forward, feed, self.steps, 0.0017, 1.0e-4)
        self.net.eval()
        return trace


def validate():
    rng = np.random.default_rng(139107)
    for shr in [(65, 72), (34, 23)]:
        m = rng.integers(0, 8, size=shr, dtype="u1")
        zone = observed(m)
        rest = m.copy()
        rest[zone == 4] = 3 - rest[zone == 4]
        pool = np.minimum(rest, 3)
        assert np.array_equal(observed(pool), zone)
        assert np.array_equal(layout.body_faces(m), layout.body_faces(rest))
        assert np.array_equal(distance(m) > 0, m == 2)
    print("No free labels in observation; foreground, distance sign, contacts OK.")


if __name__ == "__main__":
    validate()
