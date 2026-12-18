"""Primary comparisons with unbinned draw-level differences and matched error terms."""

from __future__ import annotations
import argparse
from pathlib import Path
import csv
import numpy as np
from matplotlib.ticker import MaxNLocator
from design import Page, PRINT, INK, MUTE, GRID, PAPER, METHOD, SHORT, TEAL_D, TEAL, VIOLET, RED, tint
from cells import BASE, rows
from evidence import MAIN, Results


def pack(xs, width):
    """Place each point at its true x. Move points vertically only."""
    y = np.zeros(len(xs))
    ids = []
    for j in np.argsort(xs, kind="stable"):
        ids = [i for i in ids if xs[j] - xs[i] < width]
        if ids:
            a = np.array(ids, dtype=int)
            height = np.sqrt(np.maximum(0, width**2 - np.square(xs[a] - xs[j])))
            # nearest admissible height to the axis
            candidates = np.r_[0, y[a] - height, y[a] + height]
            ok = (np.abs(candidates[:, None] - y[a]) >= height - 1.0e-8).all(1)
            y[j] = candidates[ok][np.argmin(abs(candidates[ok]))]
        ids.append(j)
    gap = np.hypot(xs[None, :] - xs[:, None], y[None, :] - y[:, None])
    assert (gap[np.triu_indices(len(xs), k=1)] >= width - 1.0e-6).all()
    return y


def signed(x):
    return f"{x:+.2f}".replace("-", "−") if abs(x) >= 0.005 else "0.00"


def source(args):
    pilot = args.preview
    d = Results(args.tables, args.out, pilot)
    assert d.ready("primary")
    delta = [r for r in rows(args.tables, "differences") if r["family"] == "typing"]
    sets = {}
    for a in MAIN[:-1]:
        t = d.c["typing", a]
        b = {int(r["block"]): float(r["delta"]) for r in delta if r["arm"] == a}
        x = np.array(list(b.values()))
        m = d.result(a)
        v = d.result("graft")
        pieces = [float(m[k]) - float(v[k]) for k in ("error_presence", "error_wrong")]
        np.testing.assert_allclose([x.mean(), sum(pieces)], float(t["mean"]), atol=1e-8)
        assert len(x) == int(t["n"]) == int(m["draws"])
        if not pilot:
            assert len(x) == 60 and sorted(b) == list(range(60))
            np.testing.assert_allclose(x.std(ddof=1), float(t["sd"]), atol=1e-8)
            assert float(t["lo"]) < x.mean() < float(t["hi"])
            assert (x > 0).sum() == int(t["win"])
        sets[a] = (x, t, pieces)
    assert len({len(q[0]) for q in sets.values()}) == 1
    return sets


def plot(args):
    data = source(args)
    arms = tuple(data)
    n = len(data[arms[0]][0])
    top, stride = 22, 44
    left, right = 62, 260
    bottom = top + len(arms) * stride
    fig = Page(PRINT, bottom + 30)
    xall = np.concatenate([v[0] for v in data.values()])
    lo = min(-2.45, xall.min() - .36)
    hi = max(8.55, xall.max() + .36)
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ticks = ticks[(ticks >= lo) & (ticks <= hi)]
    size = 3.45
    while size > 1:
        levels = [pack((data[a][0]-lo)/(hi-lo)*(right-left), size) for a in arms]
        if max(np.max(abs(y)) for y in levels) + size/2 < 9.2:
            break
        size -= .065
    if size <= 1:
        raise ValueError("stack is too dense")
    fig.panels("ab", (1.5, 342), 12.1)
    fig.text(14, 4.8, "Control", weight="bold", ha="left")
    fig.text(14, 13.5, "RimLift wins", size=7.2, ha="left", color=MUTE)
    fig.text((left+right)/2, 9, "RimLift − control", weight="bold")
    fig.text(303, 9, "Mean [95% CI]" if not args.preview else "Mean", weight="bold")
    fig.key(358, 9, TEAL, "Oil extent")
    fig.key(433, 9, VIOLET, "Oil type")
    fig.line([(2, top-4), (PRINT-2, top-4)], INK, .62)
    a = fig.ax(left, top, right-left, bottom-top)
    a.patch.set_visible(False)
    a.set_xlim(lo, hi)
    a.set_ylim(bottom, top)
    a.spines["left"].set_visible(False)
    a.set_yticks([])
    a.set_xticks(ticks)
    a.set_xlabel("Oil-type mIoU gain (points)", fontsize=8.5)
    for tick in ticks:
        a.axvline(tick, color=GRID if tick else MUTE, lw=.45 if tick else .8,
                  zorder=0, ls=(0,(1.8,2.3)) if tick else "-")
    # Each contribution is measured against zero, including offsets of opposite sign.
    b = fig.ax(353, top, 108, bottom-top)
    fig.paired_axes = (a, b)
    low = min(-1, np.floor(min(min(v[2]) for v in data.values())))
    high = max(4, np.ceil(max(max(v[2]) for v in data.values())))
    b.patch.set_visible(False)
    b.set(xlim=(low, high), ylim=(bottom, top), yticks=[])
    b.spines["left"].set_visible(False)
    b.set_xticks(np.arange(low, high+.01))
    b.set_xlabel("Error reduction (points)", fontsize=8.5)
    b.axvline(0, lw=.8, color=MUTE, zorder=1)
    output = []
    for j, arm in enumerate(arms):
        x, t, c = data[arm]
        mid = top + (j+.5)*stride
        colour = METHOD[arm]
        fig.text(2, mid-6.7, SHORT[arm], weight="bold", size=8.45, ha="left")
        wins = int((x > 0).sum())
        fig.text(2, mid+7.1, f"{wins}/{n}", ha="left", size=7.8, color=MUTE)
        # The coloured half-density is descriptive. Keep all observations at their
        # true abscissae, use one bandwidth and trim the curve to the observed range.
        base = mid-3
        grid = np.linspace(x.min(), x.max(), 360)
        density = np.exp(-.5*((grid[:, None]-x)/.35)**2).mean(axis=1)
        peak = base - 15.5*density/density.max()
        a.fill_between(grid, peak, base, facecolor=tint(colour, .43), zorder=2)
        a.plot(grid, peak, lw=.95, color=colour, zorder=3)
        a.plot([grid[0],grid[-1]], [base,base], color=colour, lw=.55, zorder=3)
        a.scatter(x, mid+9.4+levels[j], s=(size-.45)**2, marker="o",
                  edgecolors=colour, facecolors=tint(colour,.45),
                  linewidths=.38, zorder=4)
        fig.text(303, mid-6.4, signed(x.mean()), size=10.2, weight="bold")
        if not args.preview:
            l,u = float(t["lo"]),float(t["hi"])
            fig.text(303, mid+7.0, f"[{l:.2f}, {u:.2f}]".replace("-", "−"),
                     color=MUTE, size=8.4)
            a.plot([l,u], [base-4]*2, lw=1.35, marker="|", ms=4.6, mew=.85,
                   color=INK, zorder=5)
        a.plot(x.mean(), base-4, marker="D", color=INK, ms=4.7, mec=PAPER,
               mew=.45, zorder=6)
        for k, (value, col) in enumerate(zip(c, (TEAL, VIOLET))):
            pos = mid + (k-.5)*14
            b.barh(pos, value, height=8.3, color=tint(col,.71), edgecolor=col,
                   linewidth=.57, zorder=2)
            fig.text(PRINT-2, pos, signed(value), ha="right", size=8.5,
                     color=TEAL_D if k==0 else VIOLET)
        if j < len(arms)-1:
            fig.line([(2,mid+stride/2),(PRINT-2,mid+stride/2)], GRID, .46, z=0)
        output.append(
            dict(
                method=SHORT[arm],
                draws=len(x),
                mean=x.mean(),
                lo=t.get("lo"),
                hi=t.get("hi"),
                p_holm=t.get("p_holm"),
                oil_extent=c[0],
                oil_type=c[1],
            )
        )
    name = "Fig3_check" if args.preview else "Fig3"
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=output[0], lineterminator="\n")
        w.writeheader()
        w.writerows(output)
    print("Paired draws", n, "min centre separation", round(size, 2), "pt")
    fig.save(args.out, name, args.preview or args.proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, default=BASE / "derived")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--proof", action="store_true")
    plot(p.parse_args())
