"""A CT adaptation of the MedAugment policy (Liu et al., KBS 2026).

Independent NumPy/OpenCV implementation of the two-pool sampling rule.
The four geometric/appearance counts, op magnitudes and independent gates
follow NUS-Tim/MedAugment (82e5c73). We act on full mono fields in [0,1];
only posterization quantizes. Image interpolation is linear and categorical
labels use nearest neighbours. A geometric warp fills the exterior with
class 0 and intensity zero. Reflection padding is used for image filters.
"""

from __future__ import annotations
import math
import cv2
import numpy as np


def optical(x, i, L, r):
    if i in (0, 1):
        pivot = 0.0 if i == 0 else np.mean(x)
        a = (x - pivot) * r.uniform(1 - 0.04 * L, 1 + 0.04 * L) + pivot
    elif i == 2:
        p = 2 ** (8 - math.floor(8 - 0.8 * L))
        a = np.floor(np.round(x * 255.0) / p) * p / 255.0
    elif i == 3:
        f = r.uniform(0.04 * L, 0.1 * L)
        a = x + f * 9 * (x - cv2.blur(x, (3, 3)))
    elif i == 4:
        w = int(r.choice(np.arange(3, math.ceil(3 + 0.8 * L) + 2, 2)))
        a = cv2.GaussianBlur(x, (w, w), 0.0)
    elif i == 5:
        sd = np.sqrt(r.uniform(2 * L, 10 * L)) / 255.0
        a = x + sd * r.standard_normal(x.shape, dtype="f4")
    else:
        raise ValueError(i)
    return np.clip(a, 0.0, 1.0).astype("f4", copy=False)


def spatial(x, y, i, L, r):
    h, w = y.shape
    if i in (1, 2):
        return cv2.flip(x, 2 - i), cv2.flip(y, 2 - i)
    a = np.eye(2)
    b = np.zeros(2)
    if i == 0:
        theta = math.radians(r.uniform(-4 * L, 4 * L))
        c, s = math.cos(theta), math.sin(theta)
        a = np.array([[c, s], [-s, c]])
    elif i == 3:
        a *= r.uniform(1 - 0.04 * L, 1 + 0.04 * L)
    elif i in (4, 5):
        a[i - 4, 5 - i] = -math.tan(math.radians(r.uniform(0.0, 2 * L)))
    elif i in (6, 7):
        b[i - 6] = (w, h)[i - 6] * r.uniform(0.0, 0.02 * L)
    else:
        raise ValueError(i)
    b += (np.eye(2) - a) @ np.array([(w - 1) / 2, (h - 1) / 2])
    m = np.c_[a, b]
    return (
        cv2.warpAffine(x, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0),
        cv2.warpAffine(y, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0),
    )


def draw(support, scale, seed, n, level=3):
    if level not in range(1, 6):
        raise ValueError(level)
    r = np.random.default_rng(seed + 173448684)
    pairs, trace = [], []
    for j in range(n):
        row = support[j % len(support)]
        x, y = row.x, row.y
        npix, ngeo = [(1, 2), (0, 3), (0, 2), (1, 1)][r.integers(4)]
        ops = list(r.choice(6, npix, replace=False)) + list(6 + r.choice(8, ngeo, replace=False))
        r.shuffle(ops)
        used = []
        for op in ops:
            if r.random() >= 0.2 * level:
                continue
            if op < 6:
                x = optical(x, op, level, r)
            else:
                x, y = spatial(x, y, op - 6, level, r)
            used.append(int(op))
        pairs.append((scale(x), y))
        trace.append((row.key, used))
    return pairs, trace
