"""Control settings: an off-the-shelf second reader and training-crop resampling."""

from __future__ import annotations
from torch import nn
import numpy as np


class LRASPP(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large

        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=8)

    def forward(self, x):
        return self.net(x.expand(-1, 3, -1, -1))["out"]


def resample(crops, small, seed):
    """Rebalance oil-centred proposals, leaving the rest of the data stream intact."""
    r = np.random.default_rng(seed + 503411)
    for j, (_, y) in enumerate(small):
        pools = [np.flatnonzero(y.ravel() == k) for k in range(3, 8)]
        # A fixed empirical pool of 8192 pixels per available type.
        if any(map(len, pools)):
            crops.sites[j] = np.concatenate([r.choice(v, 8192) for v in pools if len(v)])
    return crops
