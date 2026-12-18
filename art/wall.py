"""A film can enter a pore and still meet the wrong material along the wall.

Use the lower median film by area in each first four-section support.
The scalar pixel loop used here is independent of the bitwise search in
analysis/fitspace.py. Both must give the same two feasibility decisions.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from numba import njit
import numpy as np
from design import (
    Page,
    PRINT,
    TONE,
    TEAL_D,
    TEAL, tint,
    GRID,
    INK,
    MUTE,
    CORE,
    CORES,
    pixels,
    bar,
    length_label,
)

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "analysis"))
import fitspace
from verify_tables import check_lock, load_csv
import cohort, corpus, learner, layout


@njit
def pose(y, oil, rim, rows, cols):
    """Return counts of admissible poses, and the closest matching host site."""
    any_site = 0
    exact = 0
    best = len(rim) + 1, 2**40, -1, -1
    for r in range(rows):
        for c in range(cols):
            ok = True
            for u, v in oil:
                if y[r + u, c + v] < 2:
                    ok = False
                    break
            if not ok:
                continue
            bad = 0
            for u, v, kind in rim:
                label = y[r + u, c + v]
                if label == 0:
                    ok = False
                    break
                bad += int((label == 1) != (kind == 1))
            if not ok:
                continue
            any_site += 1
            exact += int(bad == 0)
            d = (2 * r + 1 - rows) ** 2 + (2 * c + 1 - cols) ** 2
            if bad < best[0] or (bad == best[0] and d < best[1]):
                best = bad, d, r, c
    return any_site, exact, best


def window(x, r, c, a, b, w):
    y = r - (w - a) // 2
    z = c - (w - b) // 2
    assert min(y, z) >= 0
    part = x[y : y + w, z : z + w]
    assert part.shape == (w, w)
    return part


def example(core, hashes, fast):
    support = corpus.support(cohort.episode(core, 0))
    assert all(hashes[t.key] == t.digest for t in support)
    scale = learner.estimate(support)
    levels = np.quantile(
        np.concatenate([scale(t.x)[t.y > 0] for t in support]), [0.002, 0.998]
    )
    films = sorted(
        [q for q in layout.bodies(support, minimum=2) if q.k == 3], key=lambda z: z.area
    )
    film = films[(len(films) - 1) // 2]
    (source,) = [t for t in support if t.key == film.name]
    dest = [t for t in support if t.key != film.name]
    possible = matches = 0
    choices = []
    for n, t in enumerate(dest):
        for g in range(8):
            v = layout.transform(film.label, g)
            oil = np.argwhere(v >= 3)
            rim = np.argwhere((v == 1) | (v == 2))
            rim = np.column_stack([rim, v[tuple(rim.T)]])
            a, b, (k, d, r, c) = pose(
                t.y, oil, rim, *np.subtract(t.y.shape, v.shape) + 1
            )
            possible += a
            matches += b
            if a:
                choices.append((k, d, n, g, r, c))
    assert possible
    expected = fitspace.feasible(
        film.label, [(t.y, fitspace.index(t.y)) for t in dest], fast
    )
    assert expected == 1 + int(matches > 0)
    bad, _, n, g, r, c = min(choices)
    target = dest[n]
    v = layout.transform(film.label, g)
    h, w = v.shape
    # Orient the CT crop along with its film. Both maps are registered in
    # the frame of the chosen translation; the measured images stay intact.
    imsrc = layout.transform(scale(source.x), g)
    whole = np.zeros_like(source.y)
    y, x = film.origin
    a, b = film.label.shape
    whole[y : y + a, x : x + b] = film.label
    full = layout.transform(whole, g)
    i, j = np.argwhere(full > 0).min(axis=0)
    assert np.array_equal(full[i : i + h, j : j + w], v)
    size = 26
    record = window(imsrc, i, j, h, w, size)
    outline = window(full, i, j, h, w, size)
    scan = window(scale(target.x), r, c, h, w, size)
    original = window(target.y, r, c, h, w, size)
    host = np.minimum(original, 2)
    assert np.all(host[outline == 3] == 2)
    rim = (outline == 1) | (outline == 2)
    fail = rim & (host != outline)
    assert int(fail.sum()) == bad and (host[rim] > 0).all()
    test = host.copy()
    test[outline == 3] = 3
    test[fail] = 4
    details = (film.name, film.area, tuple(map(int, film.origin)), target.key, g, r, c)
    print(
        core,
        details,
        "shape",
        possible,
        "contact",
        matches,
        "min error",
        bad,
        "of",
        int(rim.sum()),
    )
    return (
        (record, outline, scan, host, test),
        levels,
        (f"{possible:,}", f"{matches:,}", f"{bad}/{int(rim.sum())}"),
    )


def main(args):
    os.environ["ROCK_CT"] = str(args.root.resolve())
    check_lock()
    lookup = {
        r["scan"] + "/" + r["z"]: r["pair_sha256"]
        for r in load_csv(BASE / "code" / "pixels.csv")
    }
    fast = njit(fitspace.search)
    page = Page(PRINT, 224)
    w = 58
    x = [40 + i * 62 for i in range(5)]
    dest = [375, 428, 473]
    axes = []
    labels = ("Donor CT", "Film + rim", "Host CT", "Pore map",
              "Overlay", "Shape fits", "Rim fits", "Errors")
    for p, label in zip([z + w / 2 for z in x] + dest, labels, strict=True):
        page.text(p, 7.1, label, size=8.15)
    for row, core in enumerate(CORES):
        arr, levels, details = example(core, lookup, fast)
        y = 16 + row * 64
        cy = y + w / 2
        page.panels(chr(97+row), (1.5,), y+8.5)
        page.text(18, cy, CORE[core], weight="bold", size=8.35, rotation=90)
        page.text(
            30,
            cy,
            length_label(6 * cohort.SPACING[core]),
            color=MUTE,
            size=7.9,
            rotation=90,
        )
        for col, data in enumerate(arr):
            ax = page.ax(x[col], y, w, w)
            axes.append(ax)
            if col in (0, 2):
                pixels(ax, data, window=levels)
                if col == 0:
                    bar(ax, 6)
            else:
                colors = [TONE[0], TONE[1], TONE[2], TONE[3], "#B41051"]
                if col == 1:
                    colors[0] = "#F4F6F7"
                pixels(ax, data, colors=colors)
        possible, exact = [int(d.replace(",", "")) for d in details[:2]]
        missed,total=[int(d) for d in details[2].split("/")]
        assert 0<=missed<=total and 0<=exact<=possible
        assert (missed==0)==(exact>0)
        for i, (p, value) in enumerate(zip(dest, details, strict=True)):
            page.text(
                p,
                cy-10.8,
                value,
                size=8.15,
                color=TEAL_D if i == 1 else INK,
                weight="bold" if i == 1 else "normal",
            )
        rate=exact/possible
        page.rect(351,cy+5,74,7,tint(TEAL,.16))
        if rate:
            page.rect(351,cy+5,rate*74,7,TEAL)
        page.text(447,cy+8.5,f"{rate*100:.1f}%",ha="right",size=7.7,
                  color=TEAL_D)
        page.rect(454,cy+5,38,7,"#D8E1E6")
        if missed:
            page.rect(454,cy+5,38*missed/total,7,"#B41051")
        if row < 2:
            page.line([(350, y + w + 2), (491, y + w + 2)], GRID, 0.6)
    for x0, label, colour in [
        (30, "Rock", TONE[1]),
        (106, "Fluid", TONE[2]),
        (190, "Film", TONE[3]),
        (267, "Rim mismatch", "#B41051"),
        (386, "Outside film + rim", "#F4F6F7"),
    ]:
        page.key(x0, 215, colour, label, edge=GRID if x0 == 386 else "none", size=8.2)
    page.group(axes)
    page.save(args.out, "FigS4", args.proof)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=BASE / "derived")
    ap.add_argument("--proof", action="store_true")
    main(ap.parse_args())
