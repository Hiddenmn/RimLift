"""Shared styles and alignment checks for printed figures.

Plots use original arrays at native support. The optional geometry inspector
is only a production aid; no external templates, fonts or AI artwork are
needed to reproduce the figures.
"""

from __future__ import annotations
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import Rectangle, Polygon, PathPatch
from matplotlib.colors import ListedColormap, BoundaryNorm

MM = 72 / 25.4
width_mm = 175.0
PRINT = width_mm * MM
INK = "#132736"
MUTE = "#455966"
LINE = "#BBC5C9"
GRID = "#D6DDE0"
TEAL = "#00877F"
TEAL_D = "#005F5C"
NAVY = "#283F70"
VIOLET = "#79529F"
GOLD = "#CC5421"
RED = "#B02E61"
PAPER = "#FFFFFF"
TONE = [
    "#151D25",
    "#BDC4C7",
    "#4F9DCE",
    "#FBDC38",
    "#CD357C",
    "#7553AE",
    "#008571",
    "#E36636",
]
NAMED = ["Exterior", "Rock", "Water", "Film", "Corner", "Droplet", "Column", "Cluster"]
UNRES = "#2A3457"
FREE = "#FFFFFF"
STATE = [TONE[0], TONE[1], TONE[2], UNRES, FREE]
METHOD = dict(
    d4="#536584",
    fixed="#BF447B",
    layout=GOLD,
    wide=VIOLET,
    redraw="#376CC2",
    graft=TEAL,
)
SHORT = dict(
    d4="Measured",
    fixed="Fixed mask",
    layout="Copy",
    wide="Wide copy",
    redraw="Redraw",
    graft="RimLift",
)
MARK = dict(d4="s", fixed="p", layout="D", wide="^", redraw="v", graft="o")
CORES = ("P", "B", "W")
CORE = {"P": "Pak", "B": "Bentheimer", "W": "Ketton"}
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.4,
        "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelpad": 3.5,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "ytick.color": INK,
        "xtick.color": INK,
        "ytick.labelsize": 7.8,
        "xtick.labelsize": 7.8,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 2.6,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "legend.frameon": False,
        "legend.fontsize": 7.8,
        "image.composite_image": False,
        "image.interpolation": "nearest",
        "svg.hashsalt": "RimLift",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "round",
    }
)
SCRIPTS = os.environ.get("NATURE_FIGURE_SCRIPTS")
if SCRIPTS and (Path(SCRIPTS) / "audit_panel_alignment.py").is_file():
    sys.path.insert(0, str(SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
else:
    require_matplotlib_panel_alignment = None


def tint(color, strength=0.30):
    """Mix a data colour with paper in RGB, without transparent PDF overlays."""
    rgb = np.asarray(mpl.colors.to_rgb(color))
    return mpl.colors.to_hex(1 - strength * (1 - rgb))


def load_json(f):
    return json.loads(Path(f).read_text(encoding="utf8"))


def arrays(folder, stem):
    meta = load_json(folder / (stem + ".json"))
    path = folder / (stem + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["digest"]:
        raise ValueError("source arrays changed")
    with np.load(path, allow_pickle=False) as pack:
        fields = {k: pack[k] for k in pack.files}
    return fields, meta


def length_label(nums):
    return f"{nums:g} µm"


def bar(ax, length=20, corner="right", lift=0):
    # Native coordinates, rendered with an outline on both CT and maps.
    v = ax.images[0].get_array()
    n = v.shape[1]
    x = (n * 0.06 if corner == "left" else n * 0.94 - length) - 0.5
    y = v.shape[0] * (0.928 - lift) - 0.5
    (a,) = ax.plot(
        [x, x + length], [y, y], color=PAPER, lw=1.7, solid_capstyle="butt", zorder=6
    )
    a.set_path_effects([pe.Stroke(linewidth=2.8, foreground=INK), pe.Normal()])


def pixels(ax, data, window=None, colors=None):
    if window is not None:
        ax.imshow(
            data, cmap="gray", vmin=window[0], vmax=window[1], interpolation="nearest"
        )
    elif colors is not None:
        m = ListedColormap(colors)
        n = BoundaryNorm(np.arange(-0.5, len(colors), 1), len(colors))
        if np.min(data) < 0 or np.max(data) >= len(colors):
            raise ValueError("label outside palette")
        ax.imshow(data, cmap=m, norm=n, interpolation="nearest")
    else:
        raise ValueError("missing window or palette")
    ax.set_axis_off()


class Page:
    """Position artists in printer points from the top left of the PDF."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width / 72, height / 72), dpi=320)
        self.groups = []
        self.paired_axes = None

    def pt(self, x, y):
        return (x / self.w, 1 - y / self.h)

    def ax(self, x, y, w, h):
        return self.fig.add_axes(
            [x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h]
        )

    def text(
        self,
        x,
        y,
        value,
        size=8.3,
        weight="normal",
        color=INK,
        ha="center",
        va="center",
        **opts,
    ):
        if opts.get("rotation"):
            opts.setdefault("rotation_mode", "anchor")
        return self.fig.text(
            *self.pt(x, y),
            value,
            ha=ha,
            va=va,
            fontsize=size,
            fontweight=weight,
            color=color,
            **opts,
        )

    def panels(self, labels, xs, baseline):
        """One baseline per row; reuse the same column origins across rows."""
        for label, x in zip(labels, xs, strict=True):
            self.text(x, baseline, label, size=11, weight="bold",
                      ha="left", va="baseline")

    def rect(self, x, y, w, h, fill="none", edge="none", lw=0.6, z=3):
        artist = Rectangle(
            self.pt(x, y + h),
            w / self.w,
            h / self.h,
            transform=self.fig.transFigure,
            facecolor=fill,
            edgecolor=edge,
            lw=lw,
            zorder=z,
            clip_on=False,
        )
        self.fig.add_artist(artist)
        return artist

    def line(self, coords, color=INK, lw=0.8, style="-", z=4):
        xx, yy = zip(*[self.pt(i, j) for i, j in coords])
        a = Line2D(
            xx,
            yy,
            transform=self.fig.transFigure,
            color=color,
            lw=lw,
            ls=style,
            zorder=z,
            solid_capstyle="butt",
        )
        self.fig.add_artist(a)
        return a

    def arrow(self, x0, y0, x1, y1, color=INK, lw=1.0, head=3.7, *, via=()):
        """Route in print points so the arrowhead has the same shape at any angle."""
        pts = np.array([(x0, y0), *via, (x1, y1)], dtype=float)
        delta = np.diff(pts, axis=0)
        length = np.linalg.norm(delta, axis=1)
        if np.any(length == 0):
            raise ValueError("Repeated arrow waypoint")
        direction = delta / length[:, None]
        vertices, codes = [pts[0]], [MplPath.MOVETO]
        radius = 0.
        for i, corner in enumerate(pts[1:-1]):
            radius = min(4., 0.4 * length[i], 0.4 * length[i + 1])
            vertices.extend([corner - radius * direction[i], corner,
                             corner + radius * direction[i + 1]])
            codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
        if length[-1] - radius < 2 * head:
            raise ValueError("Too little straight shaft before arrowhead")
        u, v = direction[-1]
        x, y = pts[-1] - head * direction[-1]
        # Extend the shaft just into the head so no hairline shows in print.
        vertices.append((x + 0.5 * u, y + 0.5 * v))
        codes.append(MplPath.LINETO)
        path = MplPath([self.pt(*pt) for pt in vertices], codes)
        self.fig.add_artist(PathPatch(
            path, transform=self.fig.transFigure, fill=False, edgecolor=color,
            linewidth=lw, capstyle="butt", zorder=4,
        ))
        d = head * 0.46
        corners = [
            self.pt(x1, y1),
            self.pt(x + v * d, y - u * d),
            self.pt(x - v * d, y + u * d),
        ]
        tri = Polygon(
            corners,
            closed=True,
            facecolor=color,
            edgecolor="none",
            transform=self.fig.transFigure,
            zorder=5,
        )
        self.fig.add_artist(tri)

    def key(self, x, y, color, name, edge="none", size=8.2):
        self.rect(x, y - 3.7, 7.4, 7.4, color, edge, 0.5)
        self.text(x + 10.4, y, name, size=size, ha="left")

    def group(self, axes):
        self.groups.append(list(axes))

    def save(self, out, name, proof=False):
        out.mkdir(parents=True, exist_ok=True)
        f = self.fig
        f.canvas.draw()
        renderer = f.canvas.get_renderer()
        for obj in f.findobj(mpl.text.Text):
            if obj.get_visible() and obj.get_text().strip():
                if obj.get_fontsize() < 6.0:
                    raise ValueError("text below 6 pt: " + obj.get_text())
                bb = obj.get_window_extent(renderer)
                if (
                    bb.x0 < -0.1
                    or bb.y0 < -0.1
                    or bb.x1 > f.bbox.x1 + 0.1
                    or bb.y1 > f.bbox.y1 + 0.1
                ):
                    raise ValueError(
                        ("text at crop", obj.get_text(), bb.bounds, f.bbox.bounds)
                    )
        if self.paired_axes is not None and require_matplotlib_panel_alignment:
            require_matplotlib_panel_alignment(
                f, axes=self.paired_axes, panel_ids=["a", "b"],
                row_groups=[["a", "b"]], column_groups=[],
                exemptions=[dict(panels=["b"], checks=["panel-width"],
                                 reason="The swarm spans the range of individual draws; "
                                        "the narrower bar chart shows two means per row.")],
                json_out=out / (name + ".pair.alignment.json"),
                tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
            )
        for i, axes in enumerate(self.groups, 1):
            bounds = np.array([a.get_position().bounds for a in axes])
            np.testing.assert_allclose(
                bounds[:, 2:],
                np.broadcast_to(bounds[0, 2:], bounds[:, 2:].shape),
                atol=0.0001,
            )
            ids = [f"axis{j}" for j in range(len(axes))]

            def grid(j):
                raw = {}
                tol = bounds[0, j + 2] / 3
                for idx, pos in enumerate(bounds[:, j]):
                    label = next((tag for tag in raw if abs(tag - pos) < tol), pos)
                    raw.setdefault(label, []).append(idx)
                return [
                    [ids[k] for k in sorted(v, key=lambda j0: bounds[j0, 1 - j])]
                    for v in raw.values()
                    if len(v) > 1
                ]

            if require_matplotlib_panel_alignment:
                require_matplotlib_panel_alignment(
                    f,
                    axes=axes,
                    panel_ids=ids,
                    row_groups=grid(1),
                    column_groups=grid(0),
                    json_out=out / (name + f".group{i}.alignment.json"),
                    tolerance_pt=1.5,
                    gutter_tolerance_pt=1.5,
                    strict=True,
                )
        f.savefig(
            out / (name + ".pdf"),
            dpi=600,
            metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"},
        )
        f.savefig(out / (name + ".png"), dpi=320)
        if not proof:
            f.savefig(out / (name + ".svg"), dpi=600, metadata={"Date": None})
            f.savefig(
                out / (name + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"}
            )
        print(name, round(self.w / MM, 2), round(self.h / MM, 2), "mm")
        plt.close(f)
