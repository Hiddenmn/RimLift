"""Describe the common oil templates in the primary four-section comparison.

All quantities here are available from the support before synthesis. The
event list, oil geometry and integer oil areas can be compared directly
with the metadata from the trained networks in fits.csv.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import argparse
import os
import numpy as np
from metrics import BASE, TYPES, write_csv
from verify_tables import check_lock, load_csv
import cohort


def describe(e, config, digests):
    import cv2
    import corpus
    import canvas
    import bridge
    import storefront as st

    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    t = corpus.support(e)
    assert all(item.digest == digests[item.key] for item in t)
    panels, lib = canvas.prepare_panels(
        t, e.seed, config["power"], config["load"], config["naux"]
    )
    k = np.array([b.k for b in lib], np.int32)
    area = np.array([b.area for b in lib], np.int64)
    times = np.zeros(len(lib), np.int64)
    keys = dict(episode=e.key, source=e.core, block=e.draw)
    counts = []
    bytype = []
    panels_oil = []
    mixed = np.zeros(len(lib), np.int64)
    rows = []
    for j, p in enumerate(panels):
        y = p.labels
        host = p.base[1]
        oil = y >= 3
        old = host >= 3
        n, bands = bridge.tube(oil, 2)
        nb = n - 1
        sizes = np.bincount(bands[oil], minlength=n)
        assert sizes[0] == 0 and sizes[1:].min() > 0
        donors = np.array([entry[3] for entry in p.provenance], np.int64)
        own = p.owners[oil] - 1
        assert own.min() == 0 and own.max() == len(donors) - 1
        parent = np.zeros(len(donors), np.int32)
        parent[own] = bands[oil]
        np.testing.assert_array_equal(parent[own], bands[oil])
        group_sizes = np.bincount(parent, minlength=n)
        joint = group_sizes[parent] > 1
        assert np.all(group_sizes[1:] >= 1)
        np.add.at(times, donors, 1)
        np.add.at(mixed, donors, joint.astype(np.int64))
        dims = np.bincount(y.ravel(), minlength=8)[3:]
        panels_oil.append(dims.tolist())
        expected = np.bincount(k[donors], weights=area[donors], minlength=8)[3:]
        np.testing.assert_array_equal(expected, dims)
        contact = np.array([lib[d].contact for d in donors]).sum(0)
        h = cv2.dilate((oil | old).astype("u1"), cross, iterations=8).astype(bool)
        r = cv2.dilate(oil.astype("u1"), cross).astype(bool)
        free = h & ~r & (y > 0)
        assert (h | ~oil).all()
        counts.append(st.signature((np.where(oil, y, 0),)))
        row = dict(
            **keys,
            panel=j,
            host=t[j % len(t)].key,
            components=len(donors),
            distinct=len(set(donors)),
            groups=nb,
            merged=int((group_sizes > 1).sum()),
            in_merged=int(joint.sum()),
            pixels=int(y.size),
            specimen=int((y > 0).sum()),
            oil=int(oil.sum()),
            oil_merged=int(sizes[group_sizes > 1].sum()),
            band=int((bands > 0).sum()),
            rim=int((r & ~oil).sum()),
            edit=int(h.sum()),
            free=int(free.sum()),
            before=int(old.sum()),
            moved_from=int((old & ~oil).sum()),
            moved_onto=int((oil & ~old).sum()),
            contact_rock=contact[1],
            contact_water=contact[2],
            **dict(zip(TYPES, dims, strict=True)),
        )
        assert row["oil"] == row["before"] + row["moved_onto"] - row["moved_from"]
        rows.append(row)
    for idx, name in enumerate(TYPES, 3):
        ok = k == idx
        bytype.append(
            dict(
                **keys,
                profile=name,
                profiles=int(ok.sum()),
                used=int((times[ok] > 0).sum()),
                placements=times[ok].sum(),
                largest_reuse=times[ok].max(initial=0),
                placed_in_groups=mixed[ok].sum(),
                source_pixels=area[ok].sum(),
                used_source_pixels=area[ok & (times > 0)].sum(),
                placed_pixels=times[ok] @ area[ok],
                grouped_pixels=mixed[ok] @ area[ok],
            )
        )
    digest = dict(
        **keys,
        placement=st.fingerprint([p.provenance for p in panels]),
        oil_counts_digest=st.fingerprint(panels_oil),
        oil_geometry=st.fingerprint(counts),
        eligible=len(lib),
        distinct=int((times > 0).sum()),
        placements=int(times.sum()),
        host_oil=sum(int((p.y >= 3).sum()) for p in t),
    )
    return rows, bytype, digest


def check(folder, results, partial=False):
    rows = load_csv(folder / "templates.csv")
    use = load_csv(folder / "layout_id.csv")
    types = load_csv(folder / "donors.csv")
    index = {t["episode"]: t for t in use}
    assert len(index) == len(use)
    seen = Counter()
    fields = ["components", "groups", "merged", "band", "edit", "pixels", "oil", *TYPES]
    quantities = {}
    episodes = set()
    for ep in index:
        k = [row for row in rows if row["episode"] == ep]
        ty = [row for row in types if row["episode"] == ep]
        assert len(k) == 8 and len(ty) == 5
        v = {name: sum(int(a[name]) for a in k) for name in fields}
        assert sum(int(a["used"]) for a in ty) == int(index[ep]["distinct"])
        assert sum(int(a["profiles"]) for a in ty) == int(index[ep]["eligible"])
        assert (
            sum(int(a["placements"]) for a in ty)
            == v["components"]
            == int(index[ep]["placements"])
        )
        assert sum(int(a["placed_pixels"]) for a in ty) == v["oil"]
        assert sum(int(a["grouped_pixels"]) for a in ty) == sum(
            int(a["oil_merged"]) for a in k
        )
        quantities[ep] = v
    for r in load_csv(results / "fits.csv"):
        if (
            r["n"] != "4"
            or r.get("load", "") == ""
            or (float(r["load"]), float(r["beta"])) != (2.0, 0.5)
        ):
            continue
        ep = r["item"].split("/")[0]
        if ep not in index and partial:
            continue
        t = index[ep]
        v = quantities[ep]
        for name in [
            "placement",
            "oil_counts_digest",
            "oil_geometry",
            "eligible",
            "placements",
        ]:
            if t[name] != r[name]:
                raise ValueError((ep, name, t[name], r[name]))
        for name in TYPES:
            assert int(r["aux_" + name]) == v[name]
        if r["reader"] == "u" and r["arm"] == "graft":
            for src, dst in [
                ("groups", "tubes"),
                ("merged", "tubes_merged"),
                ("band", "tube_pixels"),
                ("components", "components"),
            ]:
                assert v[src] == int(r[dst])
            assert abs(v["edit"] / v["pixels"] - float(r["editable_share"])) < 1e-11
            episodes.add(ep)
        seen[ep] += 1
    if not partial:
        assert len(episodes) == len(index) == 180
    print(
        "Verified common geometry:",
        sum(seen.values()),
        "fits and",
        len(episodes),
        "RimLift draws.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, default=BASE / "results")
    p.add_argument("--check", type=Path)
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    if a.root:
        import cv2

        cv2.setNumThreads(1)
        os.environ["ROCK_CT"] = str(a.root.resolve())
        cfg = check_lock()["recipe"]
        ceiling = cfg["main"]["blocks"]
        digests = {
            r["scan"] + "/" + r["z"]: r["pair_sha256"]
            for r in load_csv(BASE / "code" / "pixels.csv")
        }
        totals = ([], [], [])
        for i in range(min(ceiling, a.limit)):
            for core in cohort.CORES:
                rows, bytype, digest = describe(
                    cohort.episode(core, i), cfg["supply"], digests
                )
                totals[0].extend(rows)
                totals[1].extend(bytype)
                totals[2].append(digest)
            if i % 10 == 0:
                print("Draw", i)
        a.out.mkdir(parents=True, exist_ok=True)
        for name, rows in zip(
            ["templates", "donors", "layout_id"], totals, strict=True
        ):
            write_csv(a.out / (name + ".csv"), rows)
    if a.check:
        check(a.out, a.check, a.partial)


if __name__ == "__main__":
    main()
