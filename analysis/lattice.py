"""Which original oil labels are available on a stride-two reader grid?

Only the input support and the prescribed common layouts are used. We
count distinct native donor pixels within each support, before drawing
random crops. This is label visibility; it makes no assertion about CT
visibility after box averaging, or about training frequency.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import numpy as np

from metrics import BASE, TYPES, write_csv, cohort
from verify_tables import check_lock, load_csv


def phase(shape, sym, row, col):
    """Pull the origin of the reader lattice back to donor coordinates."""
    if sym & 4:
        row, col = col, row
    row += shape[0] - 1 if sym & 1 else 0
    col += shape[1] - 1 if sym & 2 else 0
    return (row % 2) * 2 + col % 2


def exercise():
    # Explicitly trace all eight orientations, both offsets and odd/even shapes.
    for h in (4, 5):
        for w in (5, 8):
            src = np.arange(h * w).reshape(h, w)
            for sym in range(8):
                target = src[::-1] if sym & 1 else src
                if sym & 2:
                    target = target[:, ::-1]
                if sym & 4:
                    target = target.T
                for dr in range(2):
                    for dc in range(2):
                        v = target[dr::2, dc::2]
                        a, b = divmod(phase(src.shape, sym, dr, dc), 2)
                        assert np.array_equal(
                            np.sort(v.ravel()), src[a::2, b::2].ravel()
                        )


def audit_one(ep, config, layout_row):
    import canvas, corpus, storefront as st

    support = corpus.support(ep)
    panels, lib = canvas.prepare_panels(
        support, ep.seed, config["power"], config["load"], config["naux"]
    )
    assert layout_row["placement"] == st.fingerprint([p.provenance for p in panels])
    assert str(len(lib)) == str(layout_row["eligible"])
    kind = np.array([b.k for b in lib])
    offsets = np.array([phase(b.mask.shape, 0, *b.origin) for b in lib])
    area = np.array(
        [
            [int(b.mask[y::2, x::2].sum()) for y in range(2) for x in range(2)]
            for b in lib
        ],
        dtype=np.int64,
    )
    assert np.array_equal(area.sum(1), [b.area for b in lib])
    orig = offsets[:, None] == np.arange(4)
    new = np.zeros_like(orig)
    times = np.zeros((len(lib), 4), np.int64)
    for p in panels:
        j = np.array([v[-1] for v in p.provenance])
        codes = np.array(
            [phase(lib[i].mask.shape, g, r, c) for r, c, g, i in p.provenance]
        )
        counts = np.bincount(kind[j], weights=area[j, codes], minlength=8)[3:]
        actual = np.bincount(p.labels[::2, ::2].ravel(), minlength=8)[3:]
        assert np.array_equal(actual, counts)
        new[j, codes] = True
        np.add.at(times, (j, codes), 1)
    assert np.array_equal(new, times > 0)
    used = np.sum(times, 1) > 0
    assert int(used.sum()) == int(layout_row["distinct"])
    assert int(times.sum()) == int(layout_row["placements"])
    baseline = (orig * area).sum(1)
    moved = (new * area).sum(1)
    both = ((orig | new) * area).sum(1)
    result = []
    for k, label in enumerate(TYPES, 3):
        m = kind == k
        result.append(
            dict(
                episode=ep.key,
                source=ep.core,
                block=ep.draw,
                profile=label,
                eligible=int(m.sum()),
                native=int(area[m].sum()),
                placements=int(times[m].sum()),
                support=int(baseline[m].sum()),
                layout=int(moved[m].sum()),
                union=int(both[m].sum()),
                missing=int((baseline[m] == 0).sum()),
                recovered=int(((baseline[m] == 0) & (moved[m] > 0)).sum()),
                all_visible=int((both[m] == area[m].sum(1)).sum()),
                grid_pixels=int((area[m] * times[m]).sum()),
            )
        )
    return result


def check(path):
    data = load_csv(path / "lattice.csv")
    index = {(r["episode"], r["profile"]): r for r in load_csv(path / "donors.csv")}
    assert len(index) == len(data) == 900
    for r in data:
        ref = index.pop((r["episode"], r["profile"]))
        assert r["source"] == ref["source"] and r["block"] == ref["block"]
        for a, b in [
            ("eligible", "profiles"),
            ("native", "source_pixels"),
            ("placements", "placements"),
        ]:
            assert int(r[a]) == int(ref[b])
        v = {k: int(r[k]) for k in r if k not in ("episode", "profile", "source")}
        assert 0 <= v["recovered"] <= v["missing"] <= v["eligible"]
        assert v["all_visible"] <= v["eligible"] - v["missing"] + v["recovered"]
        assert 0 <= v["layout"] <= v["grid_pixels"] <= int(ref["placed_pixels"])
        assert (
            max(v["support"], v["layout"])
            <= v["union"]
            <= min(v["native"], v["support"] + v["layout"])
        )
    assert not index
    for core in cohort.CORES:
        h = [r for r in data if r["source"] == core]

        def total(k):
            return sum(int(r[k]) for r in h)

        print(
            core,
            "native",
            total("native"),
            "visible (%)",
            *(
                f"{100 * total(k) / total('native'):.2f}"
                for k in ("support", "layout", "union")
            ),
            "occurrences",
            total("eligible"),
            "missing",
            total("missing"),
            "recovered",
            total("recovered"),
        )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, default=BASE / "results")
    args = p.parse_args()
    exercise()
    if args.root:
        import cv2

        os.environ["ROCK_CT"] = str(args.root.resolve())
        cv2.setNumThreads(1)
        cfg = check_lock()["recipe"]
        ref = load_csv(args.out / "layout_id.csv")
        assert len(ref) == cfg["main"]["blocks"] * 3
        result = []
        for j, m in enumerate(ref):
            e = cohort.episode(m["source"], int(m["block"]), 4)
            assert e.key == m["episode"]
            result.extend(audit_one(e, cfg["supply"], m))
            if j % 30 == 0:
                print("layouts", j + 1, "/", len(ref), flush=True)
        write_csv(args.out / "lattice.csv", result)
    check(args.out)
