"""Object-level and composition outcomes, independent of the augmentation.

A component is a maximal group of 4-adjacent pixels of one oil type. Match
two components of the same type iff their intersection-over-union exceeds
one half (strict); disjointness on each side makes the pairing unique.
No cropping, clean-up or minimum area threshold at evaluation.
"""

from __future__ import annotations
import numpy as np
from numba import njit


@njit(inline="always")
def head(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit
def components(y):
    h, w = y.shape
    out = np.zeros((h, w), np.int32)
    root = np.empty(h * w + 1, np.int32)
    t = 0
    for i in range(h):
        for j in range(w):
            q = y[i, j]
            if q < 3:
                continue
            l = out[i, j - 1] if j and y[i, j - 1] == q else 0
            u = out[i - 1, j] if i and y[i - 1, j] == q else 0
            if l == 0 and u == 0:
                t += 1
                root[t] = t
                out[i, j] = t
            elif l == 0:
                out[i, j] = u
            elif u == 0 or l == u:
                out[i, j] = l
            else:
                a = head(root, l)
                b = head(root, u)
                root[max(a, b)] = min(a, b)
                out[i, j] = min(a, b)
    code = np.zeros(t + 1, np.int32)
    code[0] = 0
    m = 0
    for i in range(1, t + 1):
        j = head(root, i)
        if i == j:
            m += 1
            code[i] = m
        else:
            code[i] = code[j]
    areas = np.zeros(m + 1, np.int64)
    labels = np.zeros(m + 1, np.uint8)
    for i in range(h):
        for j in range(w):
            if out[i, j]:
                key = code[out[i, j]]
                out[i, j] = key
                areas[key] += 1
                labels[key] = y[i, j]
    return out, areas, labels


@njit
def object_counts(gt, pr):
    a, na, ka = components(gt)
    b, nb, kb = components(pr)
    res = np.zeros((5, 3), np.int64)
    for j in range(1, len(ka)):
        res[ka[j] - 3, 0] += 1
    for j in range(1, len(kb)):
        res[kb[j] - 3, 1] += 1
    # A valid match must overlap more than half the ground truth area, hence
    # must be the unique majority candidate. Count its true intersection next.
    cand = np.zeros(len(na), np.int32)
    count = np.zeros(len(na), np.int64)
    for p, q in zip(a.ravel(), b.ravel()):
        if p == 0:
            continue
        if count[p] == 0:
            cand[p] = q
        if q == cand[p]:
            count[p] += 1
        else:
            count[p] -= 1
    count.fill(0)
    for p, q in zip(a.ravel(), b.ravel()):
        if p > 0 and q == cand[p]:
            count[p] += 1
    for p in range(1, len(na)):
        q = cand[p]
        if q > 0 and ka[p] == kb[q] and 3 * count[p] > na[p] + nb[q]:
            res[ka[p] - 3, 2] += 1
    return res


def values(pixel, objects):
    cm = np.asarray(pixel, np.float64).reshape(-1, 8, 8).sum(0)
    obs, pred = cm.sum(1)[3:], cm.sum(0)[3:]
    a, b, r = np.asarray(objects, np.float64).reshape(-1, 5, 3).sum(0).T
    assert np.all(r <= np.minimum(a, b)) and np.all(a <= obs) and np.all(b <= pred)
    f1 = 200 * r / np.maximum(1.0, a + b)
    x = obs / max(1.0, obs.sum())
    y = pred / max(1.0, pred.sum())
    discrepancy = float(0.5 * np.abs(x - y).sum()) if pred.sum() else 1.0
    return dict(
        f1_macro=float(f1[a > 0].mean()) if a.sum() else None,
        f1=[float(k) if q > 0 else None for k, q in zip(f1, a)],
        profile_tv=100 * discrepancy if obs.sum() else None,
        measured=(100 * x).tolist(),
        estimated=(100 * y).tolist(),
        area_pp=100 * float(pred.sum() - obs.sum()) / max(1.0, cm.sum()),
        fluid_pp=100
        * float(pred.sum() / max(1.0, cm[:, 2:].sum()) - obs.sum() / max(1.0, cm[2:, :].sum())),
    )


def reference(y, p):
    import cv2

    out = np.zeros((5, 3), int)
    for k in range(3, 8):
        n, a = cv2.connectedComponents(np.uint8(y == k), connectivity=4)
        m, b = cv2.connectedComponents(np.uint8(p == k), connectivity=4)
        v = np.bincount((a * m + b).ravel(), minlength=n * m).reshape(n, m)
        valid = (v * 3 > v.sum(1)[:, None] + v.sum(0)[None, :])[1:, 1:]
        assert valid.sum(0).max(initial=0) <= 1 and valid.sum(1).max(initial=0) <= 1
        out[k - 3] = (n - 1, m - 1, valid.sum())
    return out


def validate():
    rng = np.random.default_rng(54792)
    for test in range(80):
        h, w = rng.integers(1, 72, size=2)
        y = rng.integers(8, size=(h, w), dtype="u1")
        p = rng.integers(8, size=(h, w), dtype="u1")
        use = rng.random((h, w)) < rng.random()
        p[use] = y[use]
        if test == 0:
            p[:] = 0
        if test == 1:
            p[:] = y
        if test == 2:
            y[:] = 6
        if test == 3:
            y[:] = 2
        if test == 4:
            y = np.array([[3, 3]], "u1")
            p = np.array([[3, 1]], "u1")
        np.testing.assert_equal(object_counts(y, p), reference(y, p))
    print("80 component comparisons agree with exhaustive intersection tables.")


if __name__ == "__main__":
    validate()
