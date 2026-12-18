"""Repose intact components while explicitly retaining the first contact of each face."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np, cv2
import objects

CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


@dataclass
class Body:
    k: int
    uid: int
    name: str
    index: int
    area: int
    mask: np.ndarray
    label: np.ndarray
    ct: np.ndarray
    contact: np.ndarray
    origin: tuple


@dataclass
class Panel:
    intensity: np.ndarray
    labels: np.ndarray
    known: np.ndarray
    owners: np.ndarray
    provenance: list
    base: tuple | None = None


def body_faces(y):
    # Axis-aligned contact counts on the native lattice, ignoring faces off the canvas.
    count = np.zeros((8, 4), np.int64)
    for i in [0, 1]:
        u, v = np.moveaxis(y, i, 0)[:-1], np.moveaxis(y, i, 0)[1:]
        for a, b in ((u, v), (v, u)):
            m = (a >= 3) & (b < 3)
            count += np.bincount(4 * a[m] + b[m], minlength=8 * 4).reshape(8, 4)
    return count


def bodies(records, radius=1, minimum=1):
    if radius < 1:
        raise ValueError("radius must include immediate neighbours")
    out = []
    for t in records:
        c, k, bb, xy = objects.components(t.y)
        for j in np.flatnonzero(k >= 3):
            l, b, w, h, area = map(int, bb[j])
            if min(l, b, t.y.shape[0] - b - h, t.y.shape[1] - l - w) < radius or area < minimum:
                continue
            loc = np.s_[b - radius : b + h + radius, l - radius : l + w + radius]
            m = (c[loc] == j).astype("u1")
            ext = cv2.dilate(m, CROSS, iterations=radius)
            ext &= ((m > 0) | (t.y[loc] < 3)).astype("u1")
            z = t.y[loc]
            shell = cv2.dilate(m, CROSS) > m
            if np.any(z[shell] == 0):
                continue
            lab = z * ext
            cnt = np.zeros(4, "i4")
            a = np.pad(m, 1)
            sizes = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
            np.add.at(cnt, z[shell], sizes[shell].astype("i4"))
            out.append(
                Body(
                    int(k[j]),
                    len(out),
                    t.key,
                    int(j),
                    area,
                    m,
                    lab,
                    t.x[loc],
                    cnt,
                    (b - radius, l - radius),
                )
            )
    return out


def transform(a, g):
    if g & 1:
        a = a[::-1]
    if g & 2:
        a = a[:, ::-1]
    if g & 4:
        a = a.T
    return a


def weights(lib, beta=0.25, exponent=0.0, eq=0.0):
    k = np.array([b.k for b in lib])
    area = np.array([b.area for b in lib], float)
    freq = np.bincount(k, weights=area)
    p = (1 / freq[k]) ** beta * area**exponent
    if eq:
        # Optional interpolation from uniform over objects to equal expected area per class.
        p = (1 - eq) * p / p.sum() + eq * (1 / freq[k]) / (1 / freq[k]).sum()
    return p / p.sum()


def validate(p, lib, strict=True):
    q = np.zeros((8, 4), "i8")
    mx = np.zeros(8, "i8")
    for j, (_, _, _, key) in enumerate(p.provenance):
        b = lib[key]
        q[b.k] += b.contact
        mx[b.k] += b.area
    if strict:
        if not np.array_equal(q, body_faces(p.labels)):
            raise AssertionError("contact counts changed")
        if not np.array_equal(mx[3:], np.bincount(p.labels.ravel(), minlength=8)[3:]):
            raise AssertionError("typed pixel area changed")
        c, k, bb, xy = objects.components(p.labels)
        if len(k) - 1 != len(p.provenance) or min(k[1:]) < 3:
            raise AssertionError("label integrity")
    return q
