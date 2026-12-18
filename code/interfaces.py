"""One- and two-step image increments across an annotated oil contour.

We follow the directed line i -> j -> k on the four-connected grid. i is
an oil pixel; j is an adjacent water or rock site; k lies one more step
along the same axis inside the specimen. A copy with a one-pixel rim
carries (i,j) together. The next edge (j,k) crosses its nominal join.
This measures a radiographic discrepancy, not contact angle or wettability.
"""

from __future__ import annotations
from numba import njit
import numpy as np
import geostat

SCALE = 32
BINS = 8 * SCALE + 1
RANGE = 16
OFFSETS = ((-1, 0), (0, 1), (1, 0), (0, -1))


@njit
def quant(q):
    return min(BINS - 1, max(0, int(q * SCALE + 0.5)))


@njit
def add(x, y, gray, edge, faces, ray):
    h, w = y.shape
    for i in range(h):
        for j in range(w):
            t = int(y[i, j])
            a = float(x[i, j])
            gray[t, quant(a + 4.0)] += 1
            if t < 3:
                continue
            for di, dj in OFFSETS:
                u, v = i + di, j + dj
                r, s = i + 2 * di, j + 2 * dj
                if r < 0 or s < 0 or r >= h or s >= w:
                    continue
                p = int(y[u, v])
                if p != 1 and p != 2:
                    continue
                m = int(y[r, s])
                if m == 0:
                    continue
                b = float(x[u, v])
                c = float(x[r, s])
                faces[t - 3, p - 1, min(m, 3) - 1] += 1
                edge[0, t - 3, quant(abs(a - b))] += 1
                edge[1, t - 3, quant(abs(b - c))] += 1
                edge[2, t - 3, quant(abs((a + c) * 0.5 - b))] += 1
                # Follow the same normal into non-oil material. Continuing
                # past the two-pixel band checks for defects displaced outward.
                prev = b
                ray[0, quant(abs(a - b))] += 1
                for k in range(2, RANGE + 1):
                    ii = i + k * di
                    jj = j + k * dj
                    if not (0 <= ii < h and 0 <= jj < w and 0 < y[ii, jj] < 3):
                        break
                    val = float(x[ii, jj])
                    ray[k - 1, quant(abs(val - prev))] += 1
                    prev = val
    return None


def measure(pairs):
    gray = np.zeros((8, BINS), np.int64)
    edge = np.zeros((3, 5, BINS), np.int64)
    faces = np.zeros((5, 2, 3), np.int64)
    ray = np.zeros((RANGE, BINS), np.int64)
    spatial = np.zeros((len(geostat.LAGS), 3), np.int64)
    for x, y in pairs:
        spatial += geostat.counts(y)
        add(np.ascontiguousarray(x), np.ascontiguousarray(y), gray, edge, faces, ray)
    assert np.array_equal(edge.sum(-1), np.broadcast_to(faces.sum((1, 2)), edge.shape[:2]))
    assert np.array_equal(edge[0].sum(0), ray[0])
    assert (np.diff(ray.sum(1)) <= 0).all()
    return dict(gray=gray, edge=edge, faces=faces, ray=ray, spatial=spatial)


def divide(a):
    return a / a.sum(-1, keepdims=True).clip(1)


def w1(a, b):
    # On a one-dimensional evenly spaced lattice this is the area between CDFs.
    return np.abs((divide(a) - divide(b)).cumsum(-1)).sum(-1) / SCALE


def compare(a, b):
    """a and b are counts of generated and reference observations.

    First pool all outward paths. Then report a type-balanced sensitivity
    analysis on types present in both. Neither counts pixels as replicates.
    """
    if a["faces"].sum() == 0 or b["faces"].sum() == 0:
        return None
    pa, pb = (q["edge"] for q in (a, b))
    select = (pa[0].sum(-1) > 0) & (pb[0].sum(-1) > 0)
    agg = w1(pa.sum(1), pb.sum(1))
    micro = w1(pa[:, select], pb[:, select])
    tv = 0.5 * np.abs(divide(a["faces"].sum(0).ravel()) - divide(b["faces"].sum(0).ravel())).sum()
    present = (a["gray"][3:].sum(-1) > 0) & (b["gray"][3:].sum(-1) > 0)
    hist = w1(a["gray"][3:][present], b["gray"][3:][present])
    return dict(
        first=agg[0],
        join=agg[1],
        kink=agg[2],
        faces_tv=100 * tv,
        types=int(select.sum()),
        by_type=micro.mean(1) if select.any() else None,
        gray=hist.mean() if len(hist) else None,
    )


def validate():
    from scipy.stats import wasserstein_distance

    rng = np.random.default_rng(251)
    for shape in [(9, 6), (78, 83)]:
        x = (rng.random(shape) * 8 - 4).astype("f4")
        y = rng.integers(0, 8, shape, dtype=np.uint8)
        a = measure([(x, y)])
        b = measure([(x.T, y.T)])
        d = measure([(x[:, ::-1], y[:, ::-1])])
        assert all(np.array_equal(a[k], b[k]) and np.array_equal(a[k], d[k]) for k in a)
        ref = []
        for dx, dy in OFFSETS:
            for i, j in np.argwhere(y >= 3):
                if not (0 <= i + 2 * dx < len(x) and 0 <= j + 2 * dy < x.shape[1]):
                    continue
                if not (0 < y[i + dx, j + dy] < 3 and y[i + 2 * dx, j + 2 * dy]):
                    continue
                ref.append(quant(abs(x[i + dx, j + dy] - x[i + 2 * dx, j + 2 * dy])))
        assert np.array_equal(np.bincount(ref, minlength=BINS), a["edge"][1].sum(0))
        c = measure([(-x * 0.2, y)])
        test = compare(a, c)
        q = np.arange(BINS) / SCALE
        truth = wasserstein_distance(q, q, a["edge"][1].sum(0), c["edge"][1].sum(0))
        assert abs(truth - test["join"]) < 1.0e-12
    x = np.arange(RANGE + 1, dtype="f4")[None, :] * 0.25
    y = np.array([[3] + [1, 2] * (RANGE // 2)], dtype="u1")
    a = measure([(x, y)])
    assert np.all(a["ray"][:, SCALE // 4] == 1)
    y[0, 3] = 5
    b = measure([(x, y)])
    assert not b["ray"][RANGE - 3 :].any() and b["ray"][0].sum() == 3
    print("Edge counts, D4 and lattice Wasserstein distances OK.")


if __name__ == "__main__":
    validate()
