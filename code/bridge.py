"""Radiometric constraints on the oil and the narrow band spanning each joint.

Only the mean CT over oil sites of a connected tube is transferred; no CT
measurements are needed at the new locations. The field outside the tubes
extends the corrections with a damped, zero-flux Jacobi iteration.
"""

from __future__ import annotations
import cv2
import numpy as np

CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
ADJ = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)


def tube(oil, radius):
    if oil.ndim != 2 or not oil.any() or oil.dtype != bool:
        raise ValueError("oil mask")
    if int(radius) != radius or radius < 0:
        raise ValueError("radius")
    thick = cv2.dilate(oil.view("u1"), CROSS, iterations=radius)
    m, idx = cv2.connectedComponents(thick, connectivity=4)
    return m, idx


def offset(diff, oil, idx, m):
    key = idx[oil]
    w = np.bincount(key, minlength=m)
    if w[0] or not np.all(w[1:] >= 1):
        raise ValueError("unanchored region")
    total = np.bincount(key, weights=diff, minlength=m)
    return total / np.maximum(w, 1)


def extend(fixed, v, steps=24, leak=0.25):
    """Reflect the boundary node, not its interior neighbour (zero normal flux)."""
    if leak < 0 or steps < 0:
        raise ValueError("screened extension")
    a = np.ascontiguousarray(v, dtype="f4")
    filt = ADJ / (4 + leak)
    for _ in range(steps):
        nxt = cv2.filter2D(a, -1, filt, borderType=cv2.BORDER_REPLICATE)
        np.copyto(nxt, a, where=fixed)
        a = nxt
    return a


def align(x, anchor, y, rule="tube", radius=2, steps=24, leak=0.25, info=None):
    oil = y >= 3
    diff = anchor[oil].astype("f8") - x[oil]
    if not len(diff):
        raise ValueError("no oil for this template")
    shift = float(diff.mean())
    if rule == "open":
        return x
    if rule == "global":
        return x + np.float32(shift)
    n, idx = tube(oil, radius)
    c = offset(diff, oil, idx, n)
    if info is not None:
        info.update(
            tubes=n - 1,
            anchor_shift=shift,
            coverage=float((idx > 0).mean()),
            relative=float(np.std(c[idx[oil]])),
            peak=float(np.max(abs(c))),
        )
    v = c.astype("f4")[idx]
    if rule == "hard":
        return x + v
    if rule == "shift":
        v[idx > 0] = shift
    elif rule != "tube":
        raise ValueError(rule)
    return x + extend(idx != 0, v, steps, leak)


def verify():
    rng = np.random.default_rng(6323)
    for h, w, p in [(25, 26, 0.02), (100, 110, 0.001), (70, 79, 0.18), (110, 102, 0.85)]:
        y = rng.integers(0, 3, (h, w), dtype="u1")
        y[rng.random(y.shape) < p] = 3
        x, a = rng.normal(size=(2, h, w)).astype("f4")
        oil = y >= 3
        m, idx = tube(oil, 2)
        z = align(x, a, y)
        d = z - x
        assert np.max(abs(offset(a[oil] - z[oil], oil, idx, m))) < 1.0e-6
        for t in range(2):
            u = np.moveaxis(idx, t, 0)
            paired = (u[1:] > 0) & (u[:-1] > 0)
            assert np.max(abs(np.diff(np.moveaxis(d, t, 0), axis=0)[paired])) < 1.0e-6
        a2 = rng.normal(size=y.shape).astype("f4")
        a2[oil] = a[oil]
        np.testing.assert_array_equal(z, align(x, a2, y))
        np.testing.assert_allclose(z, align(x.T, a.T, y.T).T, atol=1.0e-6)
        np.testing.assert_allclose(x, align(x, x, y), atol=1.0e-6)
        np.testing.assert_allclose(z, align(z, a, y), atol=1.0e-6)
        assert np.max(abs(d)) <= np.max(abs(d[oil])) + 1.0e-6
    print(
        "Tube means, complete contact increments, support restriction, symmetry and retraction OK."
    )


if __name__ == "__main__":
    verify()
