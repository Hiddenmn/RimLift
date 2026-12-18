"""Small denoiser shared by generative arms. Output is a velocity or noise field."""

import torch
from torch import nn
from torch.nn import functional as F
import learner


class RenderNet(nn.Module):
    def __init__(self, nin=8, nout=2, widths=(24, 48, 72)):
        super().__init__()
        self.down = nn.ModuleList(
            learner.Block(a, b, 2 if i else 1)
            for i, (a, b) in enumerate(zip((nin,) + widths, widths))
        )
        self.mid = learner.Block(widths[-1], widths[-1])
        self.up = nn.ModuleList(
            learner.Block(a + b, a) for a, b in reversed(list(zip(widths, widths[1:])))
        )
        self.head = nn.Conv2d(widths[0], nout, 3, padding=1)

    def forward(self, tmp):
        x = tmp
        stk = []
        for e in self.down:
            x = e(x)
            stk.append(x)
        x = self.mid(stk.pop())
        for u in self.up:
            x = u(torch.cat((F.interpolate(x, scale_factor=2.0, mode="nearest"), stk.pop()), 1))
        return self.head(x)


class Model:
    def predict(self, z, cond, cs, sn):
        q = cond[:, :1]
        with learner.amp():
            v = self.net(torch.cat((z, cond, cs.expand_as(q), sn.expand_as(q)), 1))
        return v.float()
