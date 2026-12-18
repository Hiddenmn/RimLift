"""Preview host, direct copy and diffusion pairs on a shared CT scale.

Executed on demand by augment.py. All fields come from the same forward
pass; no inference, sampling or image registration takes place here.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "art"))
from design import TONE, NAMED, INK, MUTE, TEAL, GRID, plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

NAMES = ("Host", "Direct copy", "RimLift")


def oil_and_rim(mask):
    oil = mask >= 3
    region = oil.copy()
    for axis in (0, 1):
        here, mark = (np.moveaxis(a, axis, 0) for a in (oil, region))
        mark[1:] |= here[:-1]
        mark[:-1] |= here[1:]
    return region


def page(triplet, index, source, window=None):
    """Render the complete fields; counts always use the native grid."""
    n, m = triplet[0][1].shape
    counts = []
    for x, y in triplet:
        if x.shape != y.shape or x.shape != (n, m) or not np.isfinite(x).all():
            raise ValueError("expected finite and aligned fields")
        if y.dtype.kind not in "ui" or y.min() < 0 or y.max() > 7:
            raise ValueError("expected eight-class masks")
        counts.append(np.bincount(y.ravel().astype(np.int64), minlength=8))
    y, z = triplet[1][1], triplet[2][1]
    if not np.array_equal(y >= 3, z >= 3):
        raise ValueError("oil positions differ")
    chosen = oil_and_rim(y)
    if not np.array_equal(y[chosen], z[chosen]):
        raise ValueError("an oil type or rim label changed")
    host, labels = triplet[0]
    low, high = np.percentile(host[labels > 0], (0.2, 99.8)) if window is None else window
    if low == high:
        low, high = low - 0.5, high + 0.5
    cmap = ListedColormap(TONE)
    norm = BoundaryNorm(np.arange(9) - 0.5, 8)
    h = min(3.6, 2.80 * n / m)
    w = h * m / n
    width, height = 9.2, 2 * h + 1.83
    fig = plt.figure(figsize=(width, height))

    def label(x, top, text, size=10, align="center", **kw):
        fig.text(
            x / width,
            1 - top / height,
            text,
            ha=align,
            va="center",
            fontsize=size,
            **kw,
        )

    label(0.50, 0.15, source, 9, "left", color=MUTE)
    label(8.99, 0.15, f"Pair {index}    /    {m} × {n} px", 9, "right", color=MUTE)
    for i, (x, y) in enumerate(triplet):
        center = 1.92 + i * 2.86
        label(center, 0.42, NAMES[i], 11, weight="bold", color=TEAL if i == 2 else INK)
        for row, data in enumerate((x, y)):
            top = 0.57 + row * (h + 0.055)
            bounds = (
                (center - w / 2) / width,
                1 - (top + h) / height,
                w / width,
                h / height,
            )
            ax = fig.add_axes(bounds)
            if row:
                ax.imshow(data, cmap=cmap, norm=norm, interpolation="none")
            else:
                ax.imshow(data, cmap="gray", vmin=low, vmax=high, interpolation="none")
            ax.set_axis_off()
            if i == 0:
                label(0.26, top + h / 2, ("CT", "Labels")[row], color=MUTE, rotation=90)
    top = 2 * h + 0.86
    label(0.25, top, "Pixels", 9, "left", weight="bold")
    for j, name in enumerate(NAMED):
        center = 1.78 + 0.96 * j
        fig.add_artist(
            Rectangle(
                ((center - 0.39) / width, 1 - (top + 0.052) / height),
                0.104 / width,
                0.104 / height,
                transform=fig.transFigure,
                color=TONE[j],
                lw=0,
            )
        )
        label(center - 0.24, top, name, 9.5, "left")
        for i, row in enumerate(counts):
            label(center - 0.03, top + 0.25 + i * 0.225, f"{row[j]:,}", 9.6)
    fig.add_artist(
        Line2D(
            [0.027, 0.974],
            [1 - (top + 0.12) / height] * 2,
            lw=0.7,
            color=GRID,
            transform=fig.transFigure,
        )
    )
    for i, name in enumerate(NAMES):
        label(
            0.25,
            top + 0.25 + i * 0.225,
            name,
            9.6,
            "left",
            color=TEAL if i == 2 else INK,
        )
    return fig


def write(dest, panels, pairs, scale, source):
    if len(panels) != len(pairs) or len(panels) == 0:
        raise ValueError("expect one matched layout per pair")
    if source.startswith("synthetic exercise"):
        source = "Geometric demo   /   synthetic input"
    with PdfPages(dest, metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for i, (p, pair) in enumerate(zip(panels[:4], pairs[:4], strict=True), start=1):
            host = scale(p.base[0]), p.base[1]
            copy = scale(p.intensity), p.labels
            fig = page((host, copy, pair), i, source)
            pdf.savefig(fig)
            plt.close(fig)
    print("Pair preview:", dest)
