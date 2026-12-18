"""Multiple uses of one 2D donor, displayed after undoing placement."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from design import (
    PRINT,
    INK,
    MUTE,
    GRID,
    TEAL_D,
    TONE,
    NAMED,
    CORES,
    CORE,
    Page,
    arrays,
    pixels,
    bar,
    length_label,
    SHORT,
)

STEP = 12
N = 9
SPREAD=LinearSegmentedColormap.from_list("spread",
    ["#372365","#41579B","#219C9A","#79C5A2","#F6E77A","#FFC657"])
SPREAD.set_bad("#F1F3F5")
GAP = 2.8
LEFT = 41.5
START = 16


def draw(args):
    sources = [(c, *arrays(args.fields / c, "reuse")) for c in args.cores]
    assert len({m["tag"] for _, _, m in sources}) == 1
    axes = []
    w = (PRINT - 2 - LEFT - (N - 1) * GAP) / N
    x = [LEFT + i * (w + GAP) for i in range(N)]
    stride = w + 12.9
    bottom = START + stride*len(sources)-2.7
    p = Page(PRINT, bottom + 23)
    labels = ["Donor CT", "Oil + rim", *[f"{SHORT[arm]} {i}" for arm in
              ("layout", "graft") for i in (1, 2, 3)], "RMS"]
    for i, label in enumerate(labels):
        p.text(x[i] + w / 2, 6.8, label, size=8.2, color=TEAL_D if i >= 5 else INK)
    for j, (core, a, m) in enumerate(sources):
        top = START + stride * j
        scale = length_label(STEP * m["spacing"])
        p.panels(chr(97+j), (1.5,), top+8.5)
        p.text(18.8, top + w / 2, CORE[core], weight="bold", size=8.25, rotation=90)
        p.text(31.9, top + w / 2, scale, color=MUTE, size=7.9, rotation=90)
        q = a["donor"] > 0
        plots = [
            "original",
            "donor",
            *[arm + "_x_" + str(c) for arm in ("layout", "graft") for c in range(3)],
        ]
        for i, v in enumerate(plots):
            ax = p.ax(x[i], top, w, w)
            axes.append(ax)
            if i == 1:
                pixels(ax, a[v], colors=TONE)
            else:
                pixels(ax, a[v], window=m["window"])
            if i == 0:
                bar(ax, STEP)
            if i >= 2:
                np.testing.assert_array_equal(
                    a[v.replace("_x_", "_y_")][q], a["donor"][q]
                )
            if 2 <= i < 5:
                np.testing.assert_array_equal(a[v][q], a["original"][q])
        # CT variation on the transported oil itself, in source orientation.
        oil = a["donor"] >= 3
        v=np.stack([a[f"graft_x_{i}"].astype(float) for i in range(3)])
        rms=np.sqrt(np.mean((v-np.roll(v,1,axis=0))**2,axis=0))
        assert rms[oil].max()<=1 and oil.sum()==m["area"]
        ax=p.ax(x[-1],top,w,w)
        ax.imshow(np.ma.array(rms,mask=~oil),cmap=SPREAD,interpolation="nearest",
                  vmin=0,vmax=1)
        ax.set_axis_off()
        axes.append(ax)
        p.text(x[-1]+w/2,top+w+6.05,f"{np.sqrt(np.mean(rms[oil]**2)):.3f}",
               size=8.1,weight="bold",color=TEAL_D)
        print(core, m["class"], m["scan"], "area", m["area"], "px,", scale)
    p.group(axes)
    p.line([(2, bottom + 5), (PRINT - 2, bottom + 5)], GRID, 0.65)
    keys = np.unique(np.stack([a["donor"] for _, a, _ in sources]))
    for i, t in enumerate(keys):
        p.key(
            (14,90,147,202,251)[i],
            bottom + 14,
            TONE[t],
            NAMED[t] if t else "Not moved",
            size=8.4,
        )
    p.text(321,bottom+14,"RMS",size=8.2)
    p.text(344,bottom+14,"0",size=7.8)
    s=p.ax(351,bottom+10.2,127,7.6)
    s.imshow(np.linspace(0,1,256)[None,:],cmap=SPREAD,aspect="auto")
    s.axis("off")
    p.text(486,bottom+14,"1",size=7.8)
    p.save(
        args.out, "FigS3" + ("" if len(sources) == 3 else "_" + args.cores), args.proof
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--proof", action="store_true")
    parser.add_argument("--cores", default="".join(CORES))
    args = parser.parse_args()
    if args.cores != "".join(CORES) and not args.proof:
        parser.error("partial plate is for proof only")
    draw(args)
