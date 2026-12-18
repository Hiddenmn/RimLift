"""Whole-view development: recompose intact typed supports inside the observed cylinder."""

from __future__ import annotations
import numpy as np
import cv2
import layout


def restore_host(region):
    raw = region.x.copy()
    phase = region.y.copy()
    oil = phase >= 3
    # Fill only the removed sites, leaving the exterior intact.
    _, owner = cv2.distanceTransformWithLabels(
        (oil | (phase == 0)).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    valid = (~oil) & (phase > 0)
    idx = np.zeros(owner.max() + 1, "i4")
    idx[owner[valid]] = np.flatnonzero(valid)
    loc = idx[owner[oil]]
    phase[oil] = phase.ravel()[loc]
    raw[oil] = raw.ravel()[loc]
    return raw, phase


def panel(region, library, prob, amount, rng, keep=False, sites="any"):
    h, w = region.y.shape
    if keep:
        raw = region.x.copy()
        phase = region.y.copy()
    else:
        raw, phase = restore_host(region)
    forbidden = ((phase == 0) | (phase >= 3)).astype("u1")
    guard = cv2.dilate(forbidden, layout.CROSS)
    count = 0
    expected = np.dot(prob, [s.area for s in library])
    draws = rng.choice(len(library), round(7 * amount / expected + 100), p=prob)
    occupancy = np.zeros(phase.shape, "i4")
    events = []
    candidates = np.argwhere(region.y >= 2 if sites == "mobile" else region.y > 0)
    for j in draws:
        body = library[j]
        g = int(rng.integers(8))
        obs = layout.transform(body.label, g)
        area = obs > 0
        hh, ww = obs.shape
        if hh > h or ww > w:
            continue
        pos = candidates[rng.integers(len(candidates), size=18)] - [hh // 2, ww // 2]
        for a, b in pos:
            if a < 0 or b < 0 or a + hh > h or b + ww > w:
                continue
            z = np.s_[a : a + hh, b : b + ww]
            if not np.any(guard[z] & area):
                break
        else:
            continue
        occupancy[z][area] = len(events) + 1
        guard[z][area] = 1
        phase[z][area] = obs[area]
        raw[z][area] = layout.transform(body.ct, g)[area]
        events.append((int(a), int(b), int(g), int(j)))
        count += body.area
        if count >= amount:
            break
    p = layout.Panel(raw, phase, occupancy > 0, occupancy, events, (region.x, region.y))
    q = layout.validate(p, library, not keep)
    if keep:
        assert np.array_equal(layout.body_faces(phase), q + layout.body_faces(region.y))
    assert np.array_equal(phase == 0, region.y == 0)
    return p


def prepare_panels(support, seed, b=0.4, fac=1.2, n=8, keep=False, sites="any", minimum=2):
    rng = np.random.default_rng(seed + 138232)
    lib = layout.bodies(support, minimum=minimum)
    prob = layout.weights(lib, b)
    out = []
    for j in range(n):
        idx = j % len(support) if n >= len(support) else int((j + 0.5) * len(support) / n)
        r = support[idx]
        a = fac * float((r.y >= 3).sum())
        p = panel(r, lib, prob, a, rng, keep, sites)
        out.append(p)
    return out, lib
