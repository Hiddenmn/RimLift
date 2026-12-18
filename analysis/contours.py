"""Trace contact heterogeneity and profile continuity before the first crop.

Group by eligible native component (support) or placement (layout).
The mode for each episode uses all labelled oil-to-material faces on
its four support sections, and no auxiliary or test pixels. A mixed
profile touches both materials. A pure one can still differ from the
support mode. Grid outcomes use only the fixed upper-left labels.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import numpy as np
from metrics import BASE, TYPES, write_csv, cohort
from verify_tables import check_lock, load_csv


def support_mode(support):
    import layout

    counts = sum(layout.body_faces(a.y) for a in support).sum(0)
    assert counts[1:3].sum() > 0
    return (1 if counts[1] >= counts[2] else 2), int(counts[1]), int(counts[2])


def on_grid(y, owner):
    """Count fragments of the same native owner and links to a different one.

    On an expanded grid, insert an edge iff both endpoints are oil of
    the same native owner. This cannot fuse two source objects. Check
    for newly adjacent different owners of the same oil type separately.
    """
    import cv2

    n = int(owner.max()) + 1
    a = owner[::2, ::2]
    z = y[::2, ::2]
    assert ((a > 0) == (z >= 3)).all()
    h, w = a.shape
    u = np.zeros((2 * h - 1, 2 * w - 1), np.uint8)
    u[::2, ::2] = a > 0
    u[1::2, ::2] = (a[1:] == a[:-1]) & (a[1:] > 0)
    u[::2, 1::2] = (a[:, 1:] == a[:, :-1]) & (a[:, 1:] > 0)
    num, cc = cv2.connectedComponents(u, connectivity=4)
    table = np.zeros(num, np.int32)
    table[cc[::2, ::2]] = a
    assert (table[1:] > 0).all() and (table[cc[::2, ::2]] == a).all()
    parts = np.bincount(table[1:], minlength=n)
    seen = np.bincount(a.ravel(), minlength=n)
    linked = np.zeros(n, bool)
    for b, q in [(a, z), (a.T, z.T)]:
        hit = (b[1:] != b[:-1]) & (q[1:] == q[:-1]) & (q[1:] >= 3)
        linked[b[:-1][hit]] = True
        linked[b[1:][hit]] = True
    assert (parts <= seen).all() and not linked[0]
    return seen, parts, linked


def exercise():
    # A one-pixel-wide U loses its lower bridge. Another same-type
    # object now touches one leg. A third lies between sampled rows.
    y = np.full((7, 9), 1, np.uint8)
    c = np.zeros(y.shape, np.int32)
    c[:2, 0] = c[:2, 4] = c[1, :5] = 1
    c[:3, 6] = 2
    c[5, 3:6] = 3
    c[:3, 8] = 4
    y[c > 0] = 3
    y[c == 4] = 5
    a, k, m = on_grid(y, c)
    assert a[1:].tolist() == [2, 2, 0, 2]
    assert k[1:].tolist() == [2, 1, 0, 1]
    assert m[1:].tolist() == [True, True, False, False]
    # Compare against per-owner connected components and set-valued
    # neighbour checks on small random fields.
    import cv2

    rng = np.random.default_rng(10471)
    for _ in range(32):
        r = rng.integers(0, 11, size=(17, 20), dtype=np.int32)
        z = np.where(r == 0, 1, 3 + r % 3).astype("u1")
        _, pieces, join = on_grid(z, r)
        t = r[::2, ::2]
        for j in range(1, int(r.max()) + 1):
            mask = (t == j).astype("u1")
            assert cv2.connectedComponents(mask, connectivity=4)[0] - 1 == pieces[j]
            cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            ring = cv2.dilate(mask, cross) > mask
            assert bool(((t > 0) & (t % 3 == j % 3) & ring).any()) == join[j]


def one(ep, cfg, ref, digests):
    import canvas, corpus, objects, storefront as st, layout

    support = corpus.support(ep)
    assert all(t.digest == digests[t.key] for t in support)
    panels, lib = canvas.prepare_panels(
        support, ep.seed, cfg["power"], cfg["load"], cfg["naux"]
    )
    assert ref["placement"] == st.fingerprint([p.provenance for p in panels])
    mode, rock, water = support_mode(support)
    context = dict(
        episode=ep.key, source=ep.core, block=ep.draw, mode=mode, rock=rock, water=water
    )
    contact = np.stack([b.contact for b in lib]).astype("i8")
    assert (contact[:, [0, 3]] == 0).all()
    assert (contact[:, 1:3].sum(1) > 0).all()
    kind = np.array([b.k for b in lib])
    assert all(t.uid == i for i, t in enumerate(lib))

    def line(y, owner, index, j):
        counts, parts, links = on_grid(y, owner)
        assert len(index) == len(j)
        return np.stack((j, counts[index], parts[index], links[index]), 1).astype("i8")

    original = []
    for t in support:
        c, k, _, _ = objects.components(t.y)
        j = np.array([b.uid for b in lib if b.name == t.key], int)
        idx = np.array([lib[i].index for i in j], int)
        assert (k[idx] == kind[j]).all()
        original.append(line(t.y, c, idx, j))
    assert np.array_equal(np.concatenate(original)[:, 0], np.arange(len(lib)))
    moved = []
    for p in panels:
        j = np.array([v[3] for v in p.provenance])
        y = p.labels
        owner = np.where(y >= 3, p.owners, 0)
        assert np.array_equal(layout.body_faces(y).sum(0), contact[j].sum(0))
        moved.append(line(y, owner, np.arange(1, 1 + len(j)), j))
    for source, fields in [("support", original), ("layout", moved)]:
        idx, size, pieces, linked = np.concatenate(fields).T
        for k, name in enumerate(TYPES, 3):
            take = kind[idx] == k
            faces = contact[idx[take]]
            changed = faces[:, 3 - mode]
            mixed = (changed > 0) & (faces[:, mode] > 0)
            parts = pieces[take]
            joins = linked[take] > 0
            yield dict(
                **context,
                field=source,
                profile=name,
                n=int(take.sum()),
                faces=int(faces.sum()),
                changed=int(changed.sum()),
                mixed=int(mixed.sum()),
                differ=int((changed > 0).sum()),
                visible_pixels=int(size[take].sum()),
                lost=int((parts == 0).sum()),
                split=int((parts > 1).sum()),
                linked=int(joins.sum()),
                both=int(((parts > 1) & joins).sum()),
                separate=int(((parts == 1) & ~joins).sum()),
            )


def verify(folder):
    refs = {(r["episode"], r["profile"]): r for r in load_csv(folder / "lattice.csv")}
    assert len(refs) == 900
    rows = load_csv(folder / "contours.csv")
    pending = {(f, ep, p) for ep, p in refs for f in ("support", "layout")}
    counts = {}
    for r in rows:
        ep, p, f = r["episode"], r["profile"], r["field"]
        pending.remove((f, ep, p))
        v = refs[ep, p]
        assert r["source"] == v["source"] and r["block"] == v["block"]
        assert p in TYPES and int(r["mode"]) == (
            1 if int(r["rock"]) >= int(r["water"]) else 2
        )
        h = tuple(r[k] for k in ("mode", "rock", "water"))
        assert counts.setdefault(ep, h) == h
        old = f == "support"
        assert int(r["n"]) == int(v["eligible" if old else "placements"])
        assert int(r["visible_pixels"]) == int(v["support" if old else "grid_pixels"])
        if old:
            assert r["lost"] == v["missing"]
        a = {
            k: int(s)
            for k, s in r.items()
            if k not in ("episode", "source", "field", "profile")
        }
        assert min(a.values()) >= 0
        assert a["mixed"] <= a["differ"] <= a["n"] <= a["faces"]
        assert a["differ"] <= a["changed"] <= a["faces"]
        assert a["both"] <= min(a["linked"], a["split"])
        assert (
            a["lost"] + a["split"] + a["linked"] - a["both"] + a["separate"] == a["n"]
        )
        assert a["visible_pixels"] >= a["n"] - a["lost"] + a["split"]
    assert not pending and len(counts) == 180
    print(
        "Rims and continuity:",
        len(rows),
        "counts checked against lattice and native IDs.",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path, default=BASE / "results")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.root:
        import cv2

        cv2.setNumThreads(1)
        os.environ["ROCK_CT"] = str(args.root.resolve())
        cfg = check_lock()["recipe"]["supply"]
        refs = {r["episode"]: r for r in load_csv(args.out / "layout_id.csv")}
        digests = {
            r["scan"] + "/" + r["z"]: r["pair_sha256"]
            for r in load_csv(BASE / "code" / "pixels.csv")
        }
        exercise()
        allrows = []
        for i in range(60):
            for c in cohort.CORES:
                ep = cohort.episode(c, i)
                allrows.extend(one(ep, cfg, refs[ep.key], digests))
            if args.quick:
                print("First three supports:", len(allrows), "rows")
                return
            if i % 10 == 0:
                print("Draw", i)
        write_csv(args.out / "contours.csv", allrows)
    verify(args.out)


if __name__ == "__main__":
    main()
