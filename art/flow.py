"""One physical field through relocation, diffusion and type restoration."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from design import (
    PRINT, Page, INK, TEAL, TEAL_D, LINE, MUTE, PAPER, STATE, TONE, NAMED,
    UNRES, arrays, bar, pixels, length_label,
)

# Fixed transfer function for every block; no per-map contrast stretching.
CMAP = LinearSegmentedColormap.from_list(
    "activation", ["#141C39", "#2C3C68", "#246783", "#12A097", "#98D6AC", "#FFF2AD"]
)
SCALE = LogNorm(0.1, 2.5)


def network(p, a, info, left, right, top, bottom):
    """The captured encoder, bottleneck and decoder belong to one call."""
    mid = (left + right) / 2
    w = np.array([37, 31, 26, 26, 31, 37])
    cx = mid + np.array([-51, -32, -19.5, 19.5, 32, 51])
    cy = top + np.array([19, 63, 102, 102, 63, 19])
    p.text(mid, cy[0] + 12, "Denoiser", size=8.5, weight="bold", color=TEAL_D)
    maps = []
    for i, (x, y, side) in enumerate(zip(cx, cy, w)):
        f = a[f"rms_{i}"]
        n = 128 // info["block_strides"][i]
        assert f.shape == (n, n) and SCALE.vmin <= f.min() <= f.max() <= SCALE.vmax
        ax = p.ax(x - side / 2, y - side / 2, side, side)
        ax.imshow(f, cmap=CMAP, norm=SCALE, interpolation="nearest")
        ax.set_axis_off()
        maps.append(ax)
    for i in range(3):
        p.group([maps[i], maps[5 - i]])
    gap = 2.0
    for i in (0, 1):
        j = 5 - i
        p.arrow(cx[i] + w[i]/2 + gap, cy[i], cx[j] - w[j]/2 - gap, cy[i],
                MUTE, 0.8, 3.3)
        p.text(mid, cy[i] - 7.0, str(info["block_channels"][i]),
               size=8.1, color=INK, weight="bold")
        # Mirror the ports about the bottleneck, with the same slope at both scales.
        y0 = cy[i] + w[i]/2 + gap
        y1 = cy[i + 1] - w[i + 1]/2 - gap
        x0 = (cx[i] + cx[i + 1])/2 - (y1 - y0)
        x1 = x0 + 2 * (y1 - y0)
        p.arrow(x0, y0, x1, y1, TEAL_D)
        p.arrow(2 * mid - x1, y1, 2 * mid - x0, y0, TEAL_D)
    p.arrow(cx[2] + w[2]/2 + gap, cy[2], cx[3] - w[3]/2 - gap, cy[3], TEAL_D)
    p.text(mid, cy[2] - 19, str(info["block_channels"][2]), 8.1, "bold")

    # The current state and the predicted velocity sit under matching ports.
    # The next iteration starts only after the mask and band corrections.
    zx, vx = cx[0] - 7, cx[5] + 7
    c, r = (top + bottom) / 2, bottom - 1
    edge = cy[0] + w[0]/2 + gap
    p.text(zx, c, r"$z_\theta$", size=10.5, color=TEAL_D)
    p.arrow(zx, c - 9, zx, edge, TEAL)
    p.arrow(vx, edge, vx, c - 9, TEAL)
    p.text(vx, c, r"$\hat v_\theta$", size=10.5, color=TEAL_D)
    p.arrow(vx, c + 9, vx, cy[2] - 10, TEAL)
    p.text(vx, cy[2], r"$(P\tilde r,\,M\tilde d)$", size=9.0, color=TEAL_D)

    p.line([(vx, cy[2] + 9), (vx, r)], TEAL, 1)
    p.arrow(vx, r, mid + 17, r, TEAL)
    p.text(mid, r, r"$z_{\theta-\delta}$", 10.4, color=TEAL_D)
    p.arrow(mid - 17, r, zx, c + 9, TEAL, via=[(zx, r)])
    out = right + 3
    # Overlap the two strokes at the split to prevent a seam when rasterized.
    p.arrow(vx - 0.75, r, right + 17.5, c, TEAL, via=[(out, r), (out, c)])
    return zx


def build(data, out, proof=False):
    a, info = arrays(data, "flow")
    assert info["core"] == "B" and a["states"].shape == (21, 2, 128, 128)
    blocks, meta = arrays(data, "blocks")
    assert meta["feature_input_step"] == 15
    assert meta["trajectory"] == info["digest"] and meta["model"] == info["model"]
    assert meta["block_channels"] == [24, 48, 72, 72, 48, 24]
    q = a["condition"]

    def state(k):
        z = a["states"][k]
        ct = z[0] + a["lift"]
        sign = np.where(q == 4, 1 + (z[1] > 0).astype("u1"), q)
        return ct, sign

    x0, y0 = state(0)
    x1, y1 = state(15)
    x2, y2 = state(20)
    np.testing.assert_allclose(x2, a["graft_x"], atol=3e-7)
    np.testing.assert_array_equal(y2, np.minimum(3, a["graft_y"]))
    assert np.array_equal(a["plan_y"][q == 3], a["graft_y"][q == 3])
    images = [a["host_x"], a["lift"], x0, x1, a["graft_x"]]
    masks = [a["host_y"], q, y0, y1, a["graft_y"]]
    W = PRINT
    side, gap, y = 53.5, 19, 2
    end = y + 2 * side + gap
    # The sampled CT and label images share their positions and field of view.
    split = 11
    block = W - 15 - 7.5 - 5 * (side + split)
    cols = [15 + j * (side + split) + (block + split if j >= 3 else 0) for j in range(5)]
    p = Page(W, end + 103)
    left, right = cols[2] + side + split, cols[3] - split
    zx = network(p, blocks, meta, left, right, y, end)
    at = q.shape[0] // 2
    groups = [[], []]
    for i, label in enumerate(("CT", "Labels")):
        p.text(6, y + i * (side + gap) + side / 2, label, 8.55, rotation=90)
    for j, x in enumerate(cols):
        cx = x + side / 2
        ym = (y + end) / 2
        p.text(cx, ym + 2.6, ["Host", "Oil + rim", "Step 0", "Step 15", "Step 20"][j],
               size=8.45, color=TEAL_D if j >= 2 else INK, va="baseline")
        if j == 2:
            p.arrow(zx - 33, ym, zx - 13, ym, TEAL_D)
        elif j < 4:
            # Centre each 20 pt arrow in the space between the two labels.
            center = (x + side + cols[j + 1]) / 2 + {0: -4, 1: 1, 3: 0}[j]
            p.arrow(center - 10, ym, center + 10, ym, INK)
        for i, xx in enumerate((images, masks)):
            yy = y + i * (side + gap)
            ax = p.ax(x, yy, side, side)
            if not i:
                pixels(ax, xx[j], window=info["window"])
                if j == 0:
                    bar(ax, length=20)
            else:
                pixels(ax, xx[j], colors=TONE if j in [0, 4] else STATE)
                p.rect(x, yy, side, side, "none", "#7B8B94", 0.32)
            if j >= 2:
                at_y = yy + side * (at + .5) / q.shape[0]
                p.line([(x - 3.5, at_y), (x - .6, at_y)], INK, .9)
                p.line([(x + side + .6, at_y), (x + side + 3.5, at_y)], INK, .9)
            groups[int(j >= 3)].append(ax)
    for group in groups:
        p.group(group)
    # Each strip retains the indicated scan line in all 21 states.
    # The two fields share a clock; the bold ticks match the snapshots.
    history = [state(k) for k in range(len(a["states"]))]
    ct, material = [np.stack([pair[i][at] for pair in history]) for i in range(2)]
    np.testing.assert_array_equal(material == 3, np.tile(q[at] == 3, (21, 1)))
    np.testing.assert_array_equal(material[-1], y2[at])
    np.testing.assert_allclose(ct[-1], x2[at])
    traces = []
    mid = (cols[0] + cols[-1] + side) / 2
    width, h = mid - cols[0] - 14, 46
    for i, arr in enumerate((ct, material)):
        ax = p.ax((cols[0], mid + 14)[i], end + 10, width, h)
        if i == 0:
            pixels(ax, arr, window=info["window"])
        else:
            pixels(ax, arr, colors=STATE)
        ax.set_aspect("auto")
        ax.set_axis_on()
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([0, 32, 64, 96, 127])
        ax.tick_params(labelsize=7.4, pad=1.9, length=2.25, width=.55)
        traces.append(ax)
    p.group(traces)
    for x, label in ((cols[0] + width/2, "CT column (px)"),
                     (mid, "Step"), (cols[-1] + side - width/2, "Material column (px)")):
        p.text(x, end + 74, label, 8.25, va="baseline")
    for t in range(0, 21, 5):
        yy = end + 10 + (t + .5) * h / len(history)
        sample = t in (0, 15, 20)
        p.text(mid, yy, str(t), 8, "bold" if sample else "normal",
               TEAL_D if sample else MUTE)
        for sign in [-1, 1]:
            p.line([(mid + sign * 8.5, yy), (mid + sign * 14, yy)],
                   TEAL_D if sample else MUTE, .7)
    end += 68
    p.line([(2, end + 13), (W - 2, end + 13)], LINE, 0.5)
    for x, k in zip((2, 38, 76, 103, 139, 171, 211, 253, 295), (1, 2, 8, 9, 3, 4, 5, 6, 7)):
        color = UNRES if k == 8 else PAPER if k == 9 else TONE[k]
        label = "Oil" if k == 8 else "Free" if k == 9 else NAMED[k]
        p.key(x, end + 24, color, label, size=7.85, edge=MUTE if k == 9 else "none")
    for x in (134, 338, 445):
        p.line([(x, end + 18), (x, end + 30)], LINE, .5)
    p.text(345, end + 24, "RMS", size=7.9, ha="left")
    a0 = p.ax(370, end + 17.5, 63, 5.7)
    a0.imshow(np.geomspace(SCALE.vmin, SCALE.vmax, 256)[None, :],
              aspect="auto", cmap=CMAP, norm=SCALE)
    a0.set_axis_off()
    for tick in (0.1, 0.5, 2.5):
        p.text(370 + 63 * SCALE(tick), end + 29.2, str(tick), size=7.1)
    p.line([(453, end + 24), (453 + 20 * side / 128, end + 24)], INK, 1.7)
    p.text(W - 2, end + 24, length_label(20 * info["spacing"]), 8.2, ha="right")
    p.save(out, "Fig1", proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proof", action="store_true")
    args = parser.parse_args()
    build(args.fields, args.out, args.proof)
