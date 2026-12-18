"""Same oil placements, longer donor context: a non-generative seam control.

Extend the copied patches up to a chosen city-block radius. Every extra site
is assigned to its nearest pasted oil pixel, then mapped back to that donor
by the inverse lattice transform. Never copy a second oil component.
"""

from __future__ import annotations
import cv2
import numpy as np
import layout


def mapping(index, lib, panel):
    rows = [(0, 0, 0, 0, 0, 0, 0, 0)]
    for y, x, g, j in panel.provenance:
        b = lib[j]
        rows.append((index[b.name], y, x, g, *b.origin, *b.mask.shape))
    return np.array(rows, "i4")


def invert(table, owners, i, j):
    scan, r, c, g, br, bc, h, w = table[owners].T
    a, b = i - r, j - c
    y, x = np.where(g & 4, b, a), np.where(g & 4, a, b)
    y = br + np.where(g & 1, h - y - 1, y)
    x = bc + np.where(g & 2, w - x - 1, x)
    return scan, y, x


def extend(xt, yt, table, p, radius, feather=False, check=False):
    x = p.intensity.copy()
    y = p.labels.copy()
    oil = y >= 3
    distance, source = cv2.distanceTransformWithLabels(
        (~oil).view("u1"), cv2.DIST_L1, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest = np.zeros(int(source.max()) + 1, "i4")
    nearest[source[oil]] = p.owners[oil]
    if check:
        for a in [oil, p.known]:
            i, j = np.nonzero(a)
            k = invert(table, p.owners[i, j], i, j)
            np.testing.assert_array_equal(yt[k], y[i, j])
            np.testing.assert_array_equal(xt[k], x[i, j])
        assert np.array_equal(p.known, distance <= 1)
        assert np.array_equal(distance, cv2.distanceTransform((~oil).view("u1"), cv2.DIST_L1, 3))
    ii, jj = np.nonzero((~p.known) & (y > 0) & (distance <= radius))
    k, a, b = invert(table, nearest[source[ii, jj]], ii, jj)
    good = (a >= 0) & (b >= 0) & (a < y.shape[0]) & (b < y.shape[1])
    src = (k[good], a[good], b[good])
    valid = (yt[src] == 1) | (yt[src] == 2)
    dst = ii[good][valid], jj[good][valid]
    if feather:
        alpha = np.clip((radius + 1 - distance[dst]) / (radius // 2), 0.0, 1.0)
        x[dst] = alpha * xt[src][valid] + (1 - alpha) * x[dst]
        y[dst] = np.where(alpha > 0.5, yt[src][valid], y[dst])
    else:
        x[dst] = xt[src][valid]
        y[dst] = yt[src][valid]
    assert np.array_equal(y >= 3, oil)
    assert np.array_equal(y == 0, p.labels == 0)
    assert np.array_equal(p.labels[p.known], y[p.known])
    assert np.array_equal(layout.body_faces(y), layout.body_faces(p.labels))
    return x, y


def backgrounds(support, lib, ps, scale, radius=8, feather=False, check=False):
    if radius < 2:
        raise ValueError("use layout for the one-step control")
    xt, yt = (np.stack([getattr(r, name) for r in support]) for name in ("x", "y"))
    ids = {r.key: i for i, r in enumerate(support)}
    out = []
    for p in ps:
        x, y = extend(xt, yt, mapping(ids, lib, p), p, radius, feather, check)
        out.append((scale(x), y))
    return out
