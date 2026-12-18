"""Follow reference oil pixels through all main fits, using only the integer counts."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from design import Page, PRINT, INK, MUTE, GRID, SHORT, TEAL_D, CORE, CORES, NAMED
from cells import BASE, rows
from evidence import MAIN

DISPLAY = ("d4", "layout", "graft")
TONES = ("#138D83", "#9877BA", "#D6E0E9")
MIS = LinearSegmentedColormap.from_list("confusion",
    ["#FAF8FC", "#DCCFEA", "#B395D1", "#8860AC", "#603981", "#41245D"], N=401)


def rates(tables, preview, cells=None):
    scores = rows(tables, "scores")
    group = {a: {c: {} for c in CORES} for a in MAIN}
    blocks = set(
        int(v["block"]) for v in rows(tables, "differences") if v["family"] == "typing"
    )
    assert len(blocks) and (preview or blocks == set(range(60)))
    with np.load(tables / "counts.npz", allow_pickle=False) as z:
        counts = z["sections"]
    for r in scores:
        a, c, k = r["arm"], r["source"], int(r["block"])
        if (
            r["n"] != "4"
            or r["reader"] != "u"
            or r["mode"] != "same"
            or a not in group
            or k not in blocks
        ):
            continue
        assert c == r["scan"] and k not in group[a][c]
        i = int(r["start"])
        part = counts[i : i + int(r["planes"])]
        assert len(part) == 56 and np.all(np.diff(part[:, 0]) == 1)
        matrix = part[:, 1:65].sum(0, dtype=np.int64).reshape(8, 8)
        truth = matrix.sum(1)[3:]
        pred = matrix.sum(0)[3:]
        hit = np.diag(matrix)[3:]
        assert min(truth) > 0
        iou = 100 * hit / (truth + pred - hit)
        np.testing.assert_allclose(np.mean(iou), float(r["oil5"]), rtol=1e-10)
        group[a][c][k] = matrix

    for c in CORES:
        base = None
        for a in MAIN:
            assert set(group[a][c]) == blocks
            cm = np.stack([group[a][c][k] for k in sorted(blocks)])
            if base is None:
                base = cm[0].sum(1)
            assert np.all(cm.sum(2) == base)
            m = cm.sum(0)
            if a == "graft" and cells is not None:
                cells[c] = 100 * m[3:,3:] / m[3:].sum(1, keepdims=True)
            for i, name in enumerate(NAMED[3:], 3):
                ref = m[i].sum()
                estimated = m[:, i].sum()
                tp = m[i, i]
                other = m[i, 3:].sum() - tp
                missed = m[i, :3].sum()
                assert tp + other + missed == ref and ref > 0
                yield dict(
                    source=c,
                    arm=a,
                    oil_type=name,
                    draws=len(cm),
                    reference=int(ref),
                    predictions=int(estimated),
                    correct=int(tp),
                    mistyped=int(other),
                    missed=int(missed),
                    recall=100 * tp / ref,
                    wrong=100 * other / ref,
                    omitted=100 * missed / ref,
                    precision=100 * tp / estimated if estimated else None,
                )


def plot(args):
    cells = {}
    records = list(rates(args.tables, args.preview, cells))
    index = {(r["source"], r["arm"], r["oil_type"]): r for r in records}
    assert len(index) == len(records) == 90
    start = 84
    w = (PRINT - 2 - start) / 3
    pad = 6
    span = w - 55 - pad
    row = 10.7
    stride = 3 * row + 5.9
    top = 48
    bottom = top + 5 * stride
    fig = Page(PRINT, bottom + 129)
    columns = [start + i*w + 2 for i in range(3)]
    fig.panels("abc", columns, 26.1)
    fig.panels("def", columns, bottom+13.1)
    fig.key(102, 6, TONES[0], "Correct type")
    fig.key(210, 6, TONES[1], "Other oil type")
    fig.key(322, 6, TONES[2], "Missed oil")
    fig.text(2, 40, "Type", weight="bold", ha="left", size=8.5)
    fig.text(39, 40, "Training", weight="bold", ha="left", size=8.5)
    for i, c in enumerate(CORES):
        x = start + i * w
        fig.text(x + w * 0.5, 23, CORE[c], size=9.25, weight="bold")
        fig.line([(x + 2, 31), (x + w - 1, 31)], GRID, 0.65)
        for a, b in [(0, 0), (0.5, 50), (1, 100)]:
            fig.text(x + pad + a * span, 40, str(b), size=7.7, color=MUTE)
        for j, s in enumerate(["R (%)", "P (%)"]):
            fig.text(x + w - 36 + 23 * j, 40, s, weight="bold", size=7.3)
    fig.line([(2, top), (PRINT - 2, top)], INK, 0.6)
    for j, name in enumerate(NAMED[3:]):
        mid = top + (j + 0.5) * stride
        fig.text(2, mid, name, ha="left", size=8.1, weight="bold")
        for k, a in enumerate(DISPLAY):
            y = mid + (k - 1) * row
            fig.text(
                39,
                y,
                SHORT[a],
                size=8.05,
                ha="left",
                color=TEAL_D if a == "graft" else INK,
                weight="bold" if a == "graft" else "normal",
            )
            for i, c in enumerate(CORES):
                data = index[c, a, name]
                x = start + i * w
                base = x + pad
                for shade, field in zip(TONES, ["recall", "wrong", "omitted"]):
                    width = span * data[field] / 100
                    if width > 0:
                        fig.rect(base, y - 3.85, width, 7.7, shade)
                    base += width
                assert abs(base - (x + pad + span)) < 1.0e-6
                for u, value in enumerate([data["recall"], data["precision"]]):
                    label = "–" if value is None else f"{value:.1f}"
                    fig.text(x + w - 36 + 23 * u, y, label, size=8.0, weight="normal")
        if j < 4:
            fig.line([(2, mid + stride / 2), (PRINT - 2, mid + stride / 2)], GRID, 0.5)
    fig.line([(2, bottom), (PRINT - 2, bottom)], INK, 0.6)
    # Resolve the violet part of each RimLift bar into its four destinations.
    # Normalize against all reference pixels, not just the mistakes.
    dy, pitch = bottom + 33, 14.5
    fig.text(2, bottom+9, "RimLift", weight="bold", ha="left", color=TEAL_D)
    fig.text(10, dy+2.5*pitch, "Reference", size=8.25, color=MUTE, rotation=90)
    axes = []
    for j,name in enumerate(NAMED[3:]):
        fig.text(33, dy+(j+.5)*pitch, name, ha="left", size=8.1)
    for i,c in enumerate(CORES):
        fig.text(start+(i+.5)*w, bottom+10, CORE[c], size=9.25, weight="bold")
        left = start+i*w+1.3
        span = w-2.6
        for j,name in enumerate(NAMED[3:]):
            fig.text(left+(j+.5)*span/5, bottom+24, name, size=7.2)
        ax=fig.ax(left,dy,span,pitch*5)
        axes.append(ax)
        ax.set(xlim=(0,5),ylim=(5,0))
        ax.axis("off")
        for row_id, rowdata in enumerate(cells[c]):
            r=index[c,"graft",NAMED[3+row_id]]
            np.testing.assert_allclose([rowdata[row_id],rowdata.sum()-rowdata[row_id]],
                                       [r["recall"],r["wrong"]],atol=1e-9)
            for dest,v in enumerate(rowdata):
                if row_id==dest:
                    continue
                assert v <= 70 or args.preview
                bg=MIS(v/70)
                fig.rect(left+dest*span/5+.38,dy+row_id*pitch+.38,
                         span/5-.76,pitch-.76,bg,z=-1)
                ax.text(dest+.5,row_id+.5,f"{v:.1f}",fontsize=7.95,
                        color="white" if v>38 else INK,ha="center",va="center")
    fig.group(axes)
    yy=bottom+118
    fig.text(2,yy,"Predicted type (% of reference)",ha="left",size=8.1)
    scale=fig.ax(146,yy-3.7,328,7.4)
    scale.imshow(np.linspace(0,1,401)[None,:],aspect="auto",cmap=MIS,interpolation="nearest")
    scale.set_axis_off()
    fig.text(139,yy,"0",size=7.8)
    fig.text(485,yy,"70",size=7.8)
    name = "Fig4_check" if args.preview else "Fig4"
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(len(records), "pooled outcomes over", records[0]["draws"], "draws")
    fig.save(args.out, name, args.preview or args.proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, default=BASE / "derived")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--proof", action="store_true")
    plot(p.parse_args())
