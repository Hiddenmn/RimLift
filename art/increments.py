"""Compact matched images and CT-increment discrepancies for the same layouts.

Reads the field-of-view crops used in the supplement and all matched
histogram summaries. A subset with --pilot is an internal layout proof.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import csv
import math
import numpy as np
from matplotlib.ticker import NullLocator
from design import (
    Page,
    PRINT,
    METHOD,
    MARK,
    SHORT,
    GRID,
    INK,
    MUTE,
    TEAL_D,
    tint,
    CORE,
    TONE,
    arrays,
    pixels,
    bar,
    length_label,
    load_json,
)
from plates import key

BASE = Path(__file__).resolve().parents[1]
ARMS = ("layout", "wide", "redraw", "graft")
STYLES = ("-", (0, (3.5, 1.6)), (0, (1.5, 1.45)), "-")


def means(root, cores, proof):
    if not proof:
        assert cores == "PBW" and not load_json(root / "run.json")["partial"]
    values = {}
    with (root / "interfaces.csv").open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["reader"] != "u" or int(r["n"]) != 4 or r["arm"] not in ARMS:
                continue
            item = (r["source"], int(r["block"]), r["arm"])
            assert item not in values
            x = np.array([float(r[f"step_{i}"]) for i in range(1, 17)])
            assert np.isfinite(x).all() and (x > 0).all()
            np.testing.assert_allclose(
                [x[0], x[2:8].mean(), x[8:].mean()],
                [float(r[k]) for k in ("first", "outer", "distal")],
                rtol=1e-8,
            )
            values[item] = x
    blocks = [
        b for b in range(60) if all((c, b, m) in values for c in cores for m in ARMS)
    ]
    assert len(blocks) > 0 and (proof or len(blocks) == 60)
    print("Matched draws:", len(blocks))
    return {
        (c, m): np.mean([values[c, b, m] for b in blocks], axis=0)
        for c in cores
        for m in ARMS
    }


def panel_label(p, j, start, side, gap):
    arm = ARMS[j]
    mid = start + (j + 0.5) * side + j * gap
    offset = (16.9, 25.9, 21.3, 21.8)[j]
    here = p.ax(mid - offset, 3, 10.8, 9)
    here.axis("off")
    here.plot(
        [0, 0.5, 1],
        [0.5, 0.5, 0.5],
        ls=STYLES[j],
        marker=MARK[arm],
        markevery=[1],
        color=METHOD[arm],
        ms=4.3,
        mew=0.75,
        mec=METHOD[arm],
        mfc=METHOD[arm] if arm == "graft" else "white",
        lw=1.2,
    )
    p.text(
        mid - offset + 14.4,
        7.5,
        SHORT[arm],
        ha="left",
        weight="bold" if arm == "graft" else "normal",
        size=8.25,
        color=TEAL_D if arm == "graft" else INK,
    )


def plot(args):
    cores = args.cores
    v = means(args.tables, cores, args.pilot)
    y_min = min(u.min() for u in v.values())
    y_max = max(u.max() for u in v.values())
    # Common limits. The visible tick series is independent of relative ranking.
    lo = min(-3, math.floor(math.log10(y_min)))
    hi = max(0, math.ceil(math.log10(y_max)))
    left = 38.2
    gap = 3.2
    side = 57.2
    start = 17
    last = left + 5 * side + 4 * gap
    line_left = last + 44
    right = PRINT - 6.8
    dy = 34.2
    n = len(cores)
    end = start + (side + dy) * n - dy + 25
    p = Page(PRINT, end + 37)
    for i in range(4):
        panel_label(p, i, left + side + gap, side, gap)
    p.text(left + side / 2, 7.5, "Mask", size=8.15)
    p.text(last + 10, (start + end) / 2 + 9, r"$W_1$ (scaled CT)",
           size=9.3, rotation=90, rotation_mode="anchor")
    plots = []
    windows = []
    for j, c in enumerate(cores):
        data, meta = arrays(args.fields / c, "fields")
        assert meta["scan"] == c and meta["stage"] == "completed"
        top = start + j * (side + dy)
        p.panels("abcdef"[2*j:2*j+2], (1.5, last+5.5), top + 8.5)
        p.text(18.3, top + side / 2, CORE[c], rotation=90, weight="bold", size=8.1)
        p.text(
            29.5,
            top + side / 2,
            length_label(20 * meta["spacing"]),
            rotation=90,
            size=7.6,
            color=MUTE,
        )
        ref = data["aux_graft_y"]
        assert ref.shape == (256,256)
        middle = np.s_[64:192,64:192]
        for i, arm in enumerate((None,*ARMS)):
            x = left + i * (side + gap)
            ax = p.ax(x, top, side, side)
            windows.append(ax)
            if arm:
                y = data["aux_" + arm + "_y"]
                np.testing.assert_array_equal(
                    np.where(y >= 3, y, 0), np.where(ref >= 3, ref, 0)
                )
                pixels(ax, data["aux_"+arm+"_x"][middle],meta["window"])
                if i == 1:
                    bar(ax,20)
            else:
                pixels(ax,ref[middle],colors=TONE)
            for k,at in enumerate((2,9)):
                y=top+side+7.6+11.5*k
                if arm:
                    p.text(x+side/2,y,f"{v[c,arm][at-1]:.4f}",size=8.35,
                           color=TEAL_D if arm=="graft" else INK,
                           weight="bold" if arm=="graft" else "normal")
                else:
                    p.text(x+side/2,y,f"Step {at}",size=8.1,weight="bold",
                           color=METHOD[ARMS[k]])
        if j < n-1:
            p.line([(left,top+side+29),(last,top+side+29)],GRID,.57)
        a = p.ax(line_left, top + 1.9, right - line_left, side + 21.2)
        for at,name in zip((2,9),ARMS):
            a.axvspan(at-.42,at+.42,facecolor=tint(METHOD[name],.14),lw=0,zorder=0)
        plots.append(a)
        a.set_yscale("log")
        a.set_ylim(10 ** (lo - 0.08), 10 ** (hi + 0.04))
        yt = np.arange(lo, hi + 1)
        a.set_yticks(10.0**yt, [f"{10.0**y:g}" for y in yt])
        a.yaxis.set_minor_locator(NullLocator())
        a.set_xlim(0.62,16.38)
        a.set_xticks([2, 5, 9, 12, 16])
        a.tick_params(axis="both", which="major", pad=1.65, labelsize=7.15, length=2.2)
        a.grid(axis="y", ls="-", color=GRID, lw=0.45, zorder=0)
        if j == len(cores) - 1:
            a.set_xlabel("Distance from oil (px)", fontsize=8.1, labelpad=0.7)
        else:
            a.set_xticklabels([])
        for i, m in enumerate(ARMS):
            color = METHOD[m]
            a.plot(
                np.arange(1, 17),
                v[c, m],
                lw=1.25 if m == "graft" else 0.92,
                color=color,
                linestyle=STYLES[i],
                marker=MARK[m],
                markevery=[1, 5, 8, 12, 15],
                ms=3.25,
                mew=0.7,
                mec=color,
                mfc=color if m == "graft" else "white",
                zorder=2 + i,
            )
    p.group(windows)
    p.group(plots)
    key(p, end + 28)
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.name + ("_check_" + cores if args.pilot else "")
    with (args.out / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["source", "method", "step_px", "mean_W1"])
        for (c, m), values in v.items():
            w.writerows((CORE[c], SHORT[m], i, x) for i, x in enumerate(values, 1))
    p.save(args.out, name, args.proof or args.pilot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=BASE / "results")
    parser.add_argument("--fields", type=Path, default=BASE / "private")
    parser.add_argument("--out", type=Path, default=BASE / "derived")
    parser.add_argument("--name", default="Fig5")
    parser.add_argument("--cores", default="PBW")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--proof", action="store_true")
    plot(parser.parse_args())


if __name__ == "__main__":
    main()
