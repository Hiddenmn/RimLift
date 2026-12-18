"""Render matched CT, labels and held-section predictions from measured arrays.

Use the full set of three records produced by fields.py with --runs for
publication. A single specimen view is permitted only as a layout proof.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from design import (
    PRINT,
    INK,
    MUTE,
    GRID,
    TEAL_D,
    tint,
    TONE,
    NAMED,
    SHORT,
    CORES,
    CORE,
    Page,
    arrays,
    pixels,
    bar,
    length_label,
)

ERROR = ["#E6EBED", "#206F99", "#CD335E", "#613190"]
ERROR_LABEL = ["No oil error", "Missed oil", "False oil", "Wrong oil type"]
STEPS = 40
PAIRS = ("host", "fixed", "layout", "wide", "redraw", "graft")
ARMS = ("d4", *PAIRS[1:])
NAMES = {**SHORT, "host": "Host", "label": "Training mask", "source": "Reference"}
GAP = 3.2
START = 15


def key(p, top, grey=False):
    for k, x in enumerate((24, 86, 150, 206, 268, 334, 401), 1):
        p.key(x, top, TONE[k], NAMED[k], size=8.4)
    if grey:
        for k, x in enumerate([24, 180, 270, 348]):
            p.key(x, top + 16, ERROR[k], ERROR_LABEL[k], size=8.4)


def display(q, truth):
    u = truth >= 3
    v = q >= 3
    marks = np.select([(u & ~v), (v & ~u), u & v & (q != truth)], [1, 2, 3], default=0)
    ratios = []
    for j in range(3, 8):
        r = truth == j
        if r.any():
            ratios.append(((q == j) & r).sum() / ((q == j) | r).sum())
    assert ratios
    return marks, 100 * np.mean(ratios), len(ratios)


def stacks(args, mode):
    compact = mode == "compact"
    test = mode == "test"
    arms = (
        ("source", *ARMS)
        if test
        else (
            ("host", "layout", "wide", "redraw", "graft", "label") if compact else PAIRS
        )
    )
    group = 1 if compact else 2
    score = 22 if test else (0 if compact else 17)
    n = len(arms)
    left = 40 if compact else 30.5
    side = (PRINT - left - 2 - (n - 1) * GAP) / n
    stride = group * (side + GAP) - GAP + score
    between = 7.1
    bottom = START + len(args.cores) * (stride + between) - between
    p = Page(PRINT, bottom + 24 + 16 * test)
    for i, arm in enumerate(arms):
        label = NAMES[arm]
        highlight = arm == "graft"
        x = left + i * (side + GAP) + side / 2
        p.text(
            x,
            6.7,
            label,
            color=TEAL_D if highlight else INK,
            weight="bold" if highlight else "normal",
            size=8.25,
        )
    ax = []
    for j, core in enumerate(args.cores):
        a, meta = arrays(args.fields / core, "fields")
        assert meta["scan"] == core and meta["stage"] == "completed"
        area = "test" if test else "aux"
        reg = meta["boxes"][area]
        assert reg["side"] == 256
        tag = reg["section"].split("/")[1]
        fields = {
            k.split("_", 1)[1]: v for k, v in a.items() if k.startswith(area + "_")
        }
        top = START + j * (stride + between)
        p.panels(chr(97+j), (1.5,), top+8.5)
        length = length_label(STEPS * meta["spacing"])
        if compact:
            # Keep the scale value aligned with the source image.
            p.text(19, top + side / 2, CORE[core], size=8.1, weight="bold", rotation=90)
        else:
            p.text(19, top + side / 2, CORE[core], size=8.3, weight="bold", rotation=90)
            p.text(19, top + 1.5 * side + GAP, length, size=8.1, color=MUTE, rotation=90)
        if not test and not compact:
            original=fields["host_y"]>=3
            edited=fields["graft_y"]>=3
            removed=original & ~edited
            assert removed.sum()>0
            for arm in ("layout","wide","redraw","graft"):
                assert np.array_equal(fields[arm+"_y"]>=3,edited)
            p.text(left,top+2*side+GAP+8.7,"Vacated sites labelled rock (%)",
                   size=8.25,ha="left")
        for i, arm in enumerate(arms):
            x = left + i * (side + GAP)
            if test:
                truth = fields["truth"]
                if arm == "source":
                    images = [(fields["image"], None), (truth, TONE)]
                    foot = "mIoU"
                    p.text(x+side/2,top+2*side+GAP+5.4,"Oil union",size=7.75,color=MUTE)
                else:
                    m, s, num = display(fields[arm], truth)
                    images = [(fields[arm], TONE), (m, ERROR)]
                    # Reference/predicted oil union, counting every pixel once.
                    union=(truth>=3)|(fields[arm]>=3)
                    counts=np.bincount(m[union],minlength=4)
                    assert counts.sum()==int(union.sum()) and counts.sum()>0
                    pos=x
                    for idx in (1,2,3,0):
                        w=side*counts[idx]/counts.sum()
                        p.rect(pos,top+2*side+GAP+2.6,w,5.5,ERROR[idx])
                        pos+=w
                    np.testing.assert_allclose(pos,x+side)
                    foot = f"{s:.1f}%"
                    print(
                        reg["section"],
                        arm,
                        "crop types",
                        num,
                        foot,
                        "errors",
                        *np.bincount(m.ravel(), minlength=4)[1:],
                    )
                p.text(
                    x + side * 0.5,
                    top + 2 * side + GAP + 15.1,
                    foot,
                    size=8.1,
                    weight="bold" if arm=="graft" else "normal",
                    color=TEAL_D if arm == "graft" else INK,
                )
            elif compact and arm == "label":
                images = [(fields["graft_y"], TONE)]
            else:
                images = [(fields[arm + "_x"], None)]
                if not compact:
                    images.append((fields[arm + "_y"], TONE))
                    if i>=2:
                        rate=np.mean(fields[arm+"_y"][removed]==1)
                        under=top+2*side+GAP+8.7
                        p.rect(x,under-3,side-30,6,tint(TONE[2],.38))
                        if rate>0:
                            p.rect(x,under-3,(side-30)*rate,6,"#536584")
                        p.text(x+side-1,under,f"{100*rate:.2f}",size=8.1,ha="right",
                               weight="bold" if arm=="graft" else "normal",
                               color=TEAL_D if arm=="graft" else INK)
            for row, (a0, pal) in enumerate(images):
                assert a0.shape == (reg["side"],) * 2
                axis = p.ax(x, top + row * (side + GAP), side, side)
                ax.append(axis)
                pixels(axis, a0, meta["window"] if pal is None else None, pal)
                if i == 0 and row == 0:
                    bar(axis, STEPS)
        if compact:
            # Bar labels are outside the image to avoid changing its appearance.
            p.text(31.5, top + side / 2, length, size=7.9, color=MUTE, rotation=90)
        print("window", reg["section"], tag, length)
    nwide = n * group
    for j in range(len(args.cores)):
        p.group(ax[j * nwide : (j + 1) * nwide])
    for i in range(group):
        p.group([aa for k, aa in enumerate(ax) if k % group == i])
    p.line([(2, bottom + 5), (PRINT - 2, bottom + 5)], GRID, 0.65)
    key(p, bottom + 14, grey=test)
    label = {"compact": "Auxiliary_CT", "test": "FigS2", "pairs": "FigS1"}[mode]
    if len(args.cores) != 3:
        label += "_" + args.cores
    p.save(args.out, label, args.proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proof", action="store_true")
    parser.add_argument("--only", choices=("pairs", "test", "compact"))
    parser.add_argument("--cores", default="".join(CORES))
    args = parser.parse_args()
    if args.cores != "".join(CORES) and not args.proof:
        parser.error("partial plate is for proof only")
    for mode in [args.only] if args.only else ["pairs", "test"]:
        stacks(args, mode)
