"""Can a training profile move to any *other* support section with fixed rock?

All translations and square symmetries are allowed. A host can change fluid
assignments but not its rock mask. For the first test, oil must be in fluid
and its first ring inside the specimen. For the second, every neighbour on
the ring must also have the specified rock/fluid status. Profiles are tested
one at a time. This condition does not require simultaneous packing.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from collections import defaultdict
import os
import numpy as np
from metrics import BASE, TYPES, cohort, write_csv
from verify_tables import load_csv, check_lock


def codes(y):
    # At every valid oil centre the four bits describe solid neighbours.
    # The extra 1 keeps invalid and solid centres out of the lookup.
    a = np.ascontiguousarray(y)
    q = a[1:-1, 1:-1] >= 2
    z = np.ones(q.shape, np.uint8)
    for bit, t in enumerate((a[:-2, 1:-1], a[2:, 1:-1], a[1:-1, :-2], a[1:-1, 2:])):
        q &= t != 0
        z += (t == 1).astype("u1") << bit
    return np.where(q, z, 0)


def index(y):
    im = codes(y)
    s, t = y.shape
    bank = np.zeros((17, s, (t + 63) // 64 * 64 + 64), bool)
    bank[0, 1:-1, 1 : t - 1] = im > 0
    for k in range(1, 17):
        bank[k, 1:-1, 1 : t - 1] = im == k
    bits = np.packbits(bank, axis=-1, bitorder="little").view("<u8")
    return bits.astype(np.uint64, copy=False)


def stencil(v):
    # The bounding rectangle includes a complete one-pixel contact ring.
    oil = v[1:-1, 1:-1] >= 3
    r, c = np.where(oil)
    t = codes(v)[oil]
    assert len(t) and t.min() > 0
    # Widely spaced sites and unusual contacts first. Order affects speed only.
    first = [0, len(t) - 1, int(c.argmin()), int(c.argmax())]
    first.extend(np.flatnonzero(t != t[0])[:3])
    perm = list(dict.fromkeys(first))
    rest = np.ones(len(t), bool)
    rest[perm] = False
    perm.extend(np.flatnonzero(rest))
    return np.stack((r + 1, c + 1, t), axis=1).astype(np.int64)[perm]


def search(bits, rows, cols, sites, strict):
    # Each word represents 64 candidate translations of the top left
    # corner. The final word of each host row is a zero sentinel.
    for i in range(rows):
        for m in range((cols + 63) // 64):
            keep = np.uint64(0xFFFFFFFFFFFFFFFF)
            if cols - m * 64 < 64:
                keep = (np.uint64(1) << np.uint64(cols - m * 64)) - np.uint64(1)
            for k in range(len(sites)):
                u = i + sites[k, 0]
                v = m + sites[k, 1] // 64
                d = sites[k, 1] % 64
                slot = sites[k, 2] if strict else 0
                word = bits[slot, u, v]
                if d:
                    word = (word >> np.uint64(d)) | (
                        bits[slot, u, v + 1] << np.uint64(64 - d)
                    )
                keep &= word
                if not keep:
                    break
            if keep:
                for j in range(64):
                    if (keep >> np.uint64(j)) & np.uint64(1):
                        return i, m * 64 + j
    return -1, -1


def naive(v, y, strict):
    # Independent test by direct evaluation of every pixel in the stencil.
    h, w = v.shape
    domain = x = y > 0
    match = np.ones((y.shape[0] - h + 1, y.shape[1] - w + 1), bool)
    s, t = match.shape
    for r, c in zip(*np.nonzero(v)):
        if v[r, c] >= 3 or (strict and v[r, c] == 2):
            x = y >= 2
        elif strict:
            x = y == 1
        else:
            x = domain
        match &= x[r : r + s, c : c + t]
    return (
        tuple(np.unravel_index(match.argmax(), match.shape))
        if match.any()
        else (-1, -1)
    )


def valid(y, v, r, c, strict):
    patch = y[r : r + v.shape[0], c : c + v.shape[1]]
    assert (
        patch.shape == v.shape
        and (patch[v > 0] > 0).all()
        and (patch[v >= 3] >= 2).all()
    )
    if strict:
        assert (patch[v == 1] == 1).all() and (patch[v == 2] >= 2).all()


def test(scan):
    import cv2
    import layout

    rng = np.random.default_rng(7000)
    trials = 0
    for col in (13, 62, 63, 64, 65, 66, 80, 127, 128, 129, 191, 195):
        for k in range(40):
            bg = rng.integers(0, 7, size=(15, col), dtype=np.uint8)
            a, b = int(rng.integers(1, 7)), int(rng.integers(1, col - 1))
            y = np.zeros((a + 2, b + 2), np.uint8)
            y[1:-1, 1:-1] = rng.integers(0, 2, (a, b))
            y[1, 1] = y[-2, -2] = 1
            v = cv2.dilate(y, layout.CROSS) * rng.integers(
                1, 3, y.shape, dtype=np.uint8
            )
            v[y > 0] = 4
            if k % 3:
                s = int(rng.integers(len(bg) - a - 1))
                t = col - b - 2 if k % 3 == 1 else int(rng.integers(col - b - 1))
                bg[s : s + a + 2, t : t + b + 2] = v
            data = index(bg)
            for strict in [False, True]:
                w = scan(data, len(bg) - a - 1, col - b - 1, stencil(v), strict)
                ref = naive(v, bg, strict)
                assert w == ref, (w, ref, v.shape, bg.shape)
                if w[0] >= 0:
                    valid(bg, v, *w, strict)
                trials += 1
    print("Word-boundary and edge tests:", trials)


def feasible(v, targets, scan):
    import layout

    status = 0
    for g in range(8):
        u = layout.transform(v, g)
        z = stencil(u)
        for y, bits in targets:
            size = np.subtract(y.shape, u.shape) + 1
            if np.any(size <= 0):
                continue
            for strict in [True] if status else [True, False]:
                r, c = scan(bits, *size, z, strict)
                if r >= 0:
                    valid(y, u, r, c, strict)
                    if strict:
                        return 2
                    status = 1
    return status


def exercise(draw, core, scan, hashes):
    import corpus
    import layout

    e = cohort.episode(core, draw)
    hosts = corpus.support(e)
    assert len(hosts) == 4 and all(p.digest == hashes[p.key] for p in hosts)
    library = layout.bodies(hosts, minimum=2)
    banks = {p.key: (p.y, index(p.y)) for p in hosts}
    out = np.zeros((5, 3, 2), np.int64)
    cache = {}
    for p in library:
        key = (p.name, p.label.shape, p.label.tobytes())
        if key not in cache:
            targets = [v for name, v in banks.items() if name != p.name]
            assert len(targets) == 3
            cache[key] = feasible(p.label, targets, scan)
        out[p.k - 3, : cache[key] + 1] += [1, p.area]
    for name, t in zip(TYPES, out, strict=True):
        yield dict(
            episode=e.key,
            source=core,
            block=draw,
            profile=name,
            profiles=t[0, 0],
            source_pixels=t[0, 1],
            shape=t[1, 0],
            shape_pixels=t[1, 1],
            contact=t[2, 0],
            contact_pixels=t[2, 1],
        )


def check(folder):
    names = (
        "profiles",
        "source_pixels",
        "shape",
        "shape_pixels",
        "contact",
        "contact_pixels",
    )
    donors = {(r["episode"], r["profile"]): r for r in load_csv(folder / "donors.csv")}
    groups = defaultdict(lambda: np.zeros(6, np.int64))
    assert len(donors) == 900
    for r in load_csv(folder / "fitspace.csv"):
        d = donors.pop((r["episode"], r["profile"]))
        assert all(
            d[k] == r[k] for k in ("profiles", "source_pixels", "source", "block")
        )
        vals = np.array([int(r[k]) for k in names], np.int64)
        assert (np.diff(vals.reshape(3, 2), axis=0) <= 0).all() and (vals >= 0).all()
        groups[r["source"]] += vals
    assert not donors
    ans = []
    for name in cohort.CORES:
        a = groups[name]
        stats = 100 * a[2:].reshape(2, 2) / a[:2]
        print(
            name,
            "profiles, pixels; shape and contact (%)",
            a[:2],
            stats.ravel().round(2),
        )
        ans.append([name, *a[:2], *stats.ravel()])
    return ans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--tables", type=Path, default=BASE / "results")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--limit", type=int, default=60)
    args = parser.parse_args()
    if args.root or args.test:
        from numba import njit

        find = njit(search)
        test(find)
    if args.root:
        import cv2

        cv2.setNumThreads(1)
        assert check_lock()["recipe"]["main"]["blocks"] == 60
        if args.limit != 60:
            assert (
                args.tables.resolve() != (BASE / "results").resolve()
                and 0 < args.limit < 60
            )
        os.environ["ROCK_CT"] = str(args.root.resolve())
        sums = {
            r["scan"] + "/" + r["z"]: r["pair_sha256"]
            for r in load_csv(BASE / "code" / "pixels.csv")
        }
        rows = []
        for i in range(args.limit):
            for core in cohort.CORES:
                rows.extend(exercise(i, core, find, sums))
            if i < 2 or i % 5 == 4:
                print(f"Draw {i + 1}/{args.limit}", flush=True)
        args.tables.mkdir(exist_ok=True, parents=True)
        write_csv(args.tables / "fitspace.csv", rows)
    if (args.root or not args.test) and args.limit == 60:
        check(args.tables)
