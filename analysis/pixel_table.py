"""Inventory of original planes used by an experiment. Run after the experiment."""

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import corpus
import cohort
import import_ct
import protocol
import numpy as np


def calc(c, i, role):
    ct, m, _ = corpus.paths(c, i)
    x = import_ct.single(ct, c)
    y = corpus.label(c, i)
    h = hashlib.sha256(np.ascontiguousarray(x, dtype=import_ct.dtype(c)))
    h.update(y)
    return {
        "scan": c,
        "z": i,
        "role": role,
        "h": y.shape[0],
        "w": y.shape[1],
        "bits": 8 * x.dtype.itemsize,
        "ct_sha256": import_ct.digest(x, c),
        "mask_sha256": hashlib.sha256(y).hexdigest(),
        "pair_sha256": h.hexdigest(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--recipe", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.environ["ROCK_CT"] = str(args.root.resolve())
    if args.lock:
        record = protocol.verify(args.recipe, args.lock)
        idx = {
            (v["core"], z)
            for v in record["spec"]["training"].values()
            for z in v["support"]
        }
        tests = {
            (k, z) for k, values in record["spec"]["windows"].items() for z in values
        }
        pool = {(c, z) for c in cohort.CORES for z in range(cohort.START, cohort.END)}
        if not idx <= pool or not pool.isdisjoint(tests):
            raise ValueError("wrong pool")
        idx = pool
    else:
        idx = {(c, z) for c in cohort.CORES for z in range(cohort.START, cohort.END)}
        tests = set()
    rows = []
    for role, keys in [("support", idx), ("evaluation", tests)]:
        rows.extend(calc(c, i, role) for c, i in sorted(keys))
    for name in ("ct_sha256", "pair_sha256"):
        if len({r[name] for r in rows}) != len(rows):
            raise ValueError("duplicate " + name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(idx), "training planes", len(tests), "test planes", args.output)


if __name__ == "__main__":
    main()
