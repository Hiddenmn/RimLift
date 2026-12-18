"""Replace vacated oil by patches of measured rock and water before pasting.

This extra sensitivity analysis is separate from the original comparisons.
The known sites of the copy, including all its oil labels, are unchanged.
Each candidate patch has a single measured source for both CT and material.
"""

from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import cv2
from numba import njit

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import supply

R = 7
FILL = 4
K = 96


def centers(y):
    h, w = y.shape[1:]
    valid = np.empty_like(y)
    for j, label in enumerate(y):
        ok = ((label == 1) | (label == 2)).astype("u1")
        valid[j] = cv2.erode(
            ok,
            np.ones((2 * R + 1, 2 * R + 1), "u1"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    result = np.ascontiguousarray(
        np.transpose(np.unravel_index(np.flatnonzero(valid), valid.shape)), dtype="i4"
    )
    if not len(result):
        raise ValueError("No oil-free donor patches")
    assert np.all(
        (result[:, 1] >= R)
        & (result[:, 1] < h - R)
        & (result[:, 2] >= R)
        & (result[:, 2] < w - R)
    )
    return result


def order(label):
    """Go from boundary to interior; each 9x9 tile is written at most once."""
    n = 2 * FILL + 1
    oil = (label >= 3).astype("u1")
    pad = [(-a) % n for a in oil.shape]
    check = np.pad(oil, ((0, pad[0]), (0, pad[1])))
    at = np.argwhere(check.reshape(len(check) // n, n, -1, n).any(axis=(1, 3)))
    i, j = (n * at + FILL).T
    depth = cv2.distanceTransform(
        ((label == 0) | (label >= 3)).astype("u1"), cv2.DIST_L1, 3
    )
    d = depth[np.minimum(i, len(oil) - 1), np.minimum(j, oil.shape[1] - 1)]
    return np.stack([i, j], 1)[np.argsort(d, kind="stable")].astype("i4")


@njit(cache=False)
def fill(v, z, image, label, at, choices):
    h, w = v.shape
    src = np.empty((len(at), 3), np.int32)
    for t in range(len(at)):
        i, j = at[t]
        r0, r1 = max(-R, -i), min(R + 1, h - i)
        s0, s1 = max(-R, -j), min(R + 1, w - j)
        best = 1e30
        pick = 0
        # Match the known neighborhood (including previously filled pixels).
        # Oil and cylinder exterior are never used as target texture.
        for candidate in range(choices.shape[1]):
            d, u, b = choices[t, candidate]
            cost = 0.0
            for r in range(r0, r1):
                for s in range(s0, s1):
                    a = z[i + r, j + s]
                    if a == 0 or a >= 3:
                        continue
                    diff = float(v[i + r, j + s]) - float(image[d, u + r, b + s])
                    cost += diff * diff + (a != label[d, u + r, b + s])
                if cost >= best:
                    break
            if cost < best:
                pick = candidate
                best = cost
        d, u, b = choices[t, pick]
        src[t] = choices[t, pick]
        for r in range(max(-FILL, r0), min(FILL + 1, r1)):
            for s in range(max(-FILL, s0), min(FILL + 1, s1)):
                if z[i + r, j + s] >= 3:
                    z[i + r, j + s] = label[d, u + r, b + s]
                    v[i + r, j + s] = image[d, u + r, b + s]
    return src


def increments(v, mask):
    total = zero = 0
    mass = 0.0
    for ax in (0, 1):
        a, b = np.moveaxis(mask, ax, 0), np.moveaxis(v, ax, 0)
        ok = a[1:] & a[:-1]
        gradients = np.abs((b[1:] - b[:-1])[ok])
        total += gradients.size
        zero += int((gradients == 0).sum())
        mass += float(np.sum(gradients, dtype="f8"))
    return np.array((total, zero, mass))


def empty_hosts(bank):
    if len(bank.real) != 4 or bank.n != 8:
        raise ValueError("only the four-section setting")
    images = np.stack([x for x, y in bank.real])
    labels = np.stack([y for x, y in bank.real])
    good = centers(labels)
    rng = np.random.Generator(np.random.PCG64(bank.seed + 846326))
    clean = []
    for x, y in bank.real:
        at = order(y)
        choices = good[rng.integers(len(good), size=(len(at), K))]
        v, z = x.copy(), y.copy()
        chosen = fill(v, z, images, labels, at, choices)
        assert np.all(z < 3) and np.all((y == 0) == (z == 0))
        assert np.array_equal(v[y < 3], x[y < 3]) and np.array_equal(z[y < 3], y[y < 3])
        # A separate gather verifies that every replacement is a measured,
        # oil-free material--intensity pair with the same 2D displacement.
        tile = np.full(y.shape, -1, np.int32)
        for a, (i, j) in enumerate(at):
            tile[i - FILL : i + FILL + 1, j - FILL : j + FILL + 1] = a
        r, c = np.where(y >= 3)
        t = tile[r, c]
        assert (t >= 0).all()
        d, u, b = chosen[t].T
        g = (d, u + r - at[t, 0], b + c - at[t, 1])
        assert np.array_equal(images[g], v[r, c])
        assert np.array_equal(labels[g], z[r, c])
        clean.append((v, z, len(at)))
    return clean, len(good)


def make(bank):
    panels, meta = bank.recompose()
    hosts, size = empty_hosts(bank)
    views = []
    pixels = []
    nearest = np.zeros(3)
    actual = np.zeros(3)
    fill_grad = np.zeros(3)
    for a, (v, z, _) in enumerate(hosts):
        actual += increments(v, (z > 0) & (bank.real[a][1] < 3))
    for j, p in enumerate(panels):
        a = j % 4
        v, z, _ = hosts[a]
        _, host = bank.real[a]
        assert np.array_equal(host, p.base[1])
        replace = (host >= 3) & ~p.known
        x, y = bank.scale(p.intensity), p.labels.copy()
        nearest += increments(x, replace)
        x[replace] = v[replace]
        y[replace] = z[replace]
        fill_grad += increments(x, replace)
        np.testing.assert_array_equal(y[p.known], p.labels[p.known])
        np.testing.assert_array_equal(y >= 3, p.labels >= 3)
        np.testing.assert_array_equal(x[~replace], bank.scale(p.intensity)[~replace])
        views.append((x, y))
        pixels.append(int(replace.sum()))
    assert nearest[0] == fill_grad[0]
    return supply.Batch(
        views,
        record=dict(
            **meta,
            eligible=size,
            tiles=[v[2] for v in hosts],
            replaced=pixels,
            measured=actual,
            nearest=nearest,
            texture=fill_grad,
        ),
    )
