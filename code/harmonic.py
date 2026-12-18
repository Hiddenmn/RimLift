"""Analytic seam controls using exactly the donor oil and immediate contact map."""

from __future__ import annotations
import numpy as np
import cv2
import bridge, canvas, layout


def fix(panel, scale, method, radius=8):
    """Keep typed area and contact phases; modify only CT values."""
    p = panel
    x = scale(p.intensity)
    if method == "screen":
        # Continue the difference to the emptied host. In the free annulus the
        # update follows host gradients with a weak penalty on the correction.
        from types import SimpleNamespace

        base, _ = canvas.restore_host(SimpleNamespace(x=p.base[0], y=p.base[1]))
        base = scale(base)
        hole = cv2.dilate((p.labels >= 3).view("u1"), layout.CROSS, iterations=radius)
        unknown = (hole > 0) & (p.labels != 0) & ~p.known
        displacement = np.where(p.known, x - base, 0.0)
        shift = bridge.extend(~unknown, displacement, steps=48, leak=0.25)
        x[unknown] = np.clip(base[unknown] + shift[unknown], -4.0, 4.0)
        assert np.array_equal(x[p.known], scale(p.intensity)[p.known])
    elif method == "blur":
        # One-pixel Gaussian feathering local to the silhouette of the pasted
        # support. CT in the oil and in the exterior must not be altered.
        a = cv2.GaussianBlur(x, (7, 7), 1.0)
        ring = cv2.dilate(p.known.view("u1"), layout.CROSS, iterations=2)
        where = (ring > 0) & (p.labels > 0) & (p.labels < 3)
        x[where] = a[where]
    else:
        raise ValueError(method)
    assert np.array_equal(x[p.labels >= 3], scale(p.intensity)[p.labels >= 3])
    return x, p.labels
