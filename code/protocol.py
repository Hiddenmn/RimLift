"""Build or verify the pre-run record. No image or annotation access.

The record identifies the exact comparison list, code, split and random seeds.
It prevents accidental mixing of implementation versions. It is a local
analysis specification, not a prospective clinical or registry entry.
"""

from __future__ import annotations
from collections import Counter
import argparse
from pathlib import Path
import cohort, runner, storefront as st


def record(file):
    r = st.read(file)
    if r.get("use") != "study":
        raise ValueError("a development plan is not lockable")
    grid = list(runner.jobs(r, True))
    support = {t["episode"].key: t["episode"] for t in grid}
    if not support or len(grid) == 0:
        raise ValueError("empty study")
    for c in cohort.CORES:
        assert set(cohort.RESERVE[c]).isdisjoint(cohort.PILOT[c])
    for j in grid:
        e = j["episode"]
        if e.draw >= 10000:
            raise ValueError("development range")
        e.verify()
        assert j["scans"][0] == e.core
        assert len(j["scans"]) == len(set(j["scans"]))
        assert j["config"].steps >= 80
        assert j["config"].patch % 8 == 0 and j["config"].batch % 2 == 0
    secondary = r.get("secondary", {}).get("diagnostic", [])
    items = r["families"] + [dict(q, contrasts=[q["arm"]]) for q in secondary]
    for f in items:
        ref = f["method"]
        if f["change"] not in (-1, 1) or not f["contrasts"] or f["blocks"] < 2:
            raise ValueError(f)
        if ref in f["contrasts"] or len(set(f["contrasts"])) != len(f["contrasts"]):
            raise ValueError(f)
        for m in [ref] + f["contrasts"]:
            block = [
                (j["episode"].core, j["episode"].draw)
                for j in grid
                if j["episode"].labels == f["n"] and j["reader"] == f["reader"] and j["method"] == m
            ]
            needed = {(c, i) for c in cohort.CORES for i in range(f["blocks"])}
            if not needed.issubset(set(block)):
                raise ValueError((f, m, needed - set(block)))
    rows = [runner.job_id(j) for j in grid]
    lock = dict(
        recipe=r,
        steps=len(rows),
        episodes=len(support),
        order=st.fingerprint(rows),
        sources=st.freeze_code(),
        fit_count=dict(Counter(j["tag"] for j in grid)),
        spec=dict(
            names=cohort.NAME,
            spacing=cohort.SPACING,
            windows={c: cohort.scan_test(c) for c in cohort.SCANS},
            strata=(cohort.START, cohort.END - 1),
            seed=cohort.MASTER,
            training={k: e.properties() for k, e in support.items()},
        ),
    )
    lock["id"] = st.fingerprint(lock)
    return lock


def verify(recipe, path):
    a = st.read(path)
    b = record(recipe)
    if st.dump(a) != st.dump(b):
        diff = [k for k in b if st.dump(a.get(k)) != st.dump(b[k])]
        raise ValueError("protocol mismatch: " + ",".join(diff))
    return b


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    if args.create:
        if args.lock.exists():
            raise FileExistsError(args.lock)
        output = record(args.recipe)
        st.json_file(args.lock, output)
    info = verify(args.recipe, args.lock)
    print(info["id"], info["steps"], "fits", info["episodes"], "training sets", info["fit_count"])
