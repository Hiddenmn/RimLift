"""How much does the wall search depend on exact agreement?

For each source oil profile, minimize the number of distinct rim pixels
that change between rock and fluid over every pose satisfying the shape
condition. Count the area that can move as a function of the allowed
fraction of changed contacts. The host rock never moves in this search.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import os
import time
import numpy as np
import fitspace as geom
from metrics import BASE, TYPES, cohort, write_csv
from verify_tables import load_csv, check_lock

TAIL = np.array([int(i & -i).bit_length() - 1 for i in range(256)], dtype=np.int32)


def minimum(y, valid, stencil, rim, h, w, best, limit):
    # Iterate 64 horizontal positions at once. An oil pixel must lie in
    # fluid inside a complete cross, which also tests all rim sites.
    rows = y.shape[0] - h + 1
    cols = y.shape[1] - w + 1
    for i in range(rows):
        for m in range((cols + 63) // 64):
            ok = np.uint64(0xFFFFFFFFFFFFFFFF)
            if cols - 64 * m < 64:
                ok = (np.uint64(1) << np.uint64(cols - 64 * m)) - np.uint64(1)
            for k in range(len(stencil)):
                r = i + stencil[k, 0]
                c = m + stencil[k, 1] // 64
                d = stencil[k, 1] % 64
                word = valid[r, c]
                if d:
                    word = (word >> np.uint64(d)) | (
                        valid[r, c + 1] << np.uint64(64 - d)
                    )
                ok &= word
                if not ok:
                    break
            if not ok:
                continue
            start = 64 * m
            while ok:
                if not (ok & np.uint64(0xFFFF)):
                    ok >>= np.uint64(16)
                    start += 16
                    continue
                if not (ok & np.uint64(255)):
                    ok >>= np.uint64(8)
                    start += 8
                j = start + TAIL[ok & np.uint64(255)]
                miss = 0
                for k in range(len(rim)):
                    got = y[i + rim[k, 0], j + rim[k, 1]] == 1
                    miss += int(got != (rim[k, 2] == 1))
                    if miss >= best:
                        break
                if miss < best:
                    best = miss
                    if best <= limit:
                        return best
                ok &= ok - np.uint64(1)
    return best


def border(label):
    a, b = np.nonzero((label == 1) | (label == 2))
    v = np.column_stack((a, b, label[a, b])).astype("i8")
    # A dispersed order tends to reject bad placements earlier.
    k = max(1, len(v) // 5)
    while np.gcd(k, len(v)) != 1:
        k += 1
    return np.ascontiguousarray(v[(np.arange(len(v)) * k) % len(v)])


def trial(v, dest, scan, search):
    import layout

    sites = len(border(v))
    maps = []
    for g in range(8):
        a = layout.transform(v, g)
        st = geom.stencil(a)
        maps.append((a, st))
        for y, bits in dest:
            h, w = np.subtract(y.shape, a.shape) + 1
            if min(h, w) > 0 and search(bits, h, w, st, True)[0] >= 0:
                return sites, 0
    # We now know that at least one mismatch is necessary. Values greater
    # than 'sites' mark the absence of a shape-compatible placement.
    best = sites + 1
    for a, st in maps:
        rim = border(a)
        for y, bits in dest:
            best = scan(y, bits[0], st, rim, *a.shape, best, 1)
            if best == 1:
                return sites, 1
    return sites, best


def brute(v, y):
    h, w = v.shape
    m, n = np.subtract(y.shape, v.shape) + 1
    edge = (v == 1) | (v == 2)
    fail = edge.sum() + 1
    if min(m, n) <= 0:
        return fail
    # Direct enumeration. The host may exchange oil and water.
    windows = np.lib.stride_tricks.sliding_window_view(y, (h, w))
    keep = (windows[:, :, v >= 3] >= 2).all(2) & (windows[:, :, edge] > 0).all(2)
    cost = ((windows[:, :, edge] == 1) != (v[edge] == 1)).sum(2)
    return int(cost[keep].min(initial=fail))


def test(scan, search):
    import cv2, layout

    rng = np.random.default_rng(20261217)
    n = 0
    for width in [7, 13, 63, 64, 65, 66, 100, 127, 128, 129, 143, 257]:
        for i in range(27):
            target = rng.integers(0, 7, (13, width), dtype=np.uint8)
            a, b = rng.integers([1, 1], [9, min(10, width - 1)])
            part = np.zeros((a + 2, b + 2), np.uint8)
            part[1:-1, 1:-1] = rng.integers(0, 2, (a, b))
            part[1, 1] = part[-2, -2] = 1
            z = cv2.dilate(part, layout.CROSS) * rng.integers(
                1, 3, part.shape, dtype=np.uint8
            )
            z[part > 0] = 3
            if i % 3:
                patch = target[-a - 2 :, -b - 2 :]
                patch[:] = z
                if i % 3 == 1:
                    r, c = border(z)[0, :2]
                    patch[r, c] = 3 - patch[r, c]
            bits = geom.index(target)
            ref = []
            for g in range(8):
                p = layout.transform(z, g)
                e = border(p)
                got = scan(target, bits[0], geom.stencil(p), e, *p.shape, len(e) + 1, 0)
                ref.append(brute(p, target))
                assert got == ref[-1], (g, got, ref[-1])
                n += 1
            assert trial(z, [(target, bits)], scan, search) == (len(e), min(ref))
    print(n, "pose checks and", n // 8, "complete searches OK")


def exercise(i, core, scan, search, sums):
    import corpus, layout

    e = cohort.episode(core, i)
    support = corpus.support(e)
    assert len(support) == 4 and all(t.digest == sums[t.key] for t in support)
    data = {t.key: (t.y, geom.index(t.y)) for t in support}
    memo = {}
    groups = Counter()
    for p in layout.bodies(support, minimum=2):
        k = (p.name, p.label.shape, p.label.tobytes())
        if k not in memo:
            targets = [v for name, v in data.items() if name != p.name]
            assert len(targets) == 3
            memo[k] = trial(p.label, targets, scan, search)
        total, bad = memo[k]
        groups[p.k - 3, total, bad, 0] += 1
        groups[p.k - 3, total, bad, 1] += p.area
    for k, q, u, measure in sorted(groups):
        if measure == 0:
            yield dict(
                episode=e.key,
                source=core,
                block=i,
                profile=TYPES[k],
                rim=q,
                changed=(u if u <= q else -1),
                profiles=groups[k, q, u, 0],
                source_pixels=groups[k, q, u, 1],
            )


def curve(folder, limit=60):
    counts = defaultdict(lambda: np.zeros((3, 2), np.int64))
    total = defaultdict(int)
    mass = defaultdict(lambda: np.zeros(101, np.int64))
    for r in load_csv(folder / "tolerance.csv"):
        core = r["source"]
        assert int(r["block"]) < limit
        assert r["episode"] == cohort.episode(core, int(r["block"])).key
        key = (r["episode"], r["profile"])
        n, k, a, b = (
            int(r[j]) for j in ["rim", "changed", "profiles", "source_pixels"]
        )
        assert n > 0 and -1 <= k <= n and a > 0 and b >= a * 2
        counts[key][0] += [a, b]
        total[core] += b
        if k >= 0:
            counts[key][1] += [a, b]
            mass[core][(100 * k + n - 1) // n] += b
        if k == 0:
            counts[key][2] += [a, b]
    num = 0
    for r in load_csv(folder / "fitspace.csv"):
        if int(r["block"]) >= limit:
            continue
        key = (r["episode"], r["profile"])
        names = [
            "profiles",
            "source_pixels",
            "shape",
            "shape_pixels",
            "contact",
            "contact_pixels",
        ]
        expected = [int(r[x]) for x in names]
        np.testing.assert_array_equal(counts[key].ravel(), expected)
        counts.pop(key)
        num += 1
    assert not counts and num == limit * 3 * 5
    return {c: mass[c].cumsum() * 100 / total[c] for c in cohort.CORES}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test or a.root:
        from numba import njit
        import cv2

        cv2.setNumThreads(1)
        scan, search = njit(minimum), njit(geom.search)
        test(scan, search)
    if a.root:
        assert check_lock()["recipe"]["main"]["blocks"] == 60
        if a.limit != 60:
            assert (
                0 < a.limit < 60 and a.tables.resolve() != (BASE / "results").resolve()
            )
        os.environ["ROCK_CT"] = str(a.root.resolve())
        sums = {
            r["scan"] + "/" + r["z"]: r["pair_sha256"]
            for r in load_csv(BASE / "code" / "pixels.csv")
        }
        a.tables.mkdir(exist_ok=True, parents=True)
        rows = []
        t = time.perf_counter()
        for i in range(a.limit):
            for core in cohort.CORES:
                rows.extend(exercise(i, core, scan, search, sums))
                if not i or core == cohort.CORES[-1]:
                    print(
                        i + 1,
                        core,
                        len(rows),
                        round(time.perf_counter() - t, 1),
                        flush=True,
                    )
        write_csv(a.tables / "tolerance.csv", rows)
    if a.root or not a.test:
        for k, v in curve(a.tables, a.limit).items():
            print(k, v[[0, 1, 5, 10, 20, 25, 50, 75, 100]].round(3))
