"""Native-grid measurements for support-only object statistics."""

from __future__ import annotations
import cv2
import numpy as np


def components(y, avoid_border=True):
    oy = (y >= 3).astype(np.uint8)
    num, c, bb, xy = cv2.connectedComponentsWithStats(oy, connectivity=4, ltype=cv2.CV_32S)
    ids = c[oy > 0]
    table = np.bincount(ids * 8 + y[oy > 0], minlength=8 * num).reshape(num, 8)
    k = table.argmax(1)
    area = bb[:, 4]
    clean = table.max(1) == area
    if avoid_border:
        clean[np.unique(np.r_[c[:, 0], c[:, -1], c[0], c[-1]])] = False
    k[~clean] = 0
    return c, k, bb, xy
