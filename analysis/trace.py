"""Compare synthetic or support distributions with a *fixed* real test stack.

The writer of reference histograms is a post-fit tool. It never changes a
training result. Given the distributed counts, comparing distributions is CPU
only and reads neither CT nor masks. Histogram ordinates are standardized CT.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import csv
import os
import numpy as np
from metrics import read, write_csv, ARRAYS, TYPES
import corpus
import interfaces
import geostat

KEYS = ("item", "block", "source", "n", "reader", "arm", "seed")


def fit_table(folder):
    with (folder / "fits.csv").open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if r.get("hist_index")]


def key(row):
    return row["source"], float(row["rock"]), float(row["unit"])


def reference(folder, root, lock=None):
    h = read(folder / "run.json")
    if h["final"] and (lock is None or read(lock)["id"] != h["lock"]):
        raise ValueError("Expected the same verified final plan as used for fitting")
    os.environ["ROCK_CT"] = str(Path(root).resolve())
    evalset = corpus.Evaluation(h["final"])
    keys = sorted(set(map(key, fit_table(folder))))
    # Optional preview cache: never read a cache when exporting complete results.
    saved = {}
    dest = folder / "reference.npz"
    if h["partial"] and h["final"] and dest.exists():
        with np.load(dest, allow_pickle=False) as old:
            if "lock" in old and str(old["lock"]) == h["lock"]:
                fields = {k: old[k] for k in ARRAYS}
                for j, (s, d) in enumerate(
                    zip(old["source"], old["scale"], strict=True)
                ):
                    saved[(s, *d)] = {k: val[j] for k, val in fields.items()}
    out = []
    for i, (scan, level, unit) in enumerate(keys):
        if unit <= 0:
            raise ValueError("nonpositive contrast scale")
        if (scan, level, unit) in saved:
            out.append(saved[(scan, level, unit)])
            continue
        data = evalset.pairs(scan)
        hists = interfaces.measure(
            ((np.clip((p.x - level) / unit, -4.0, 4.0), p.y) for p in data)
        )
        out.append(hists)
        if i % 25 == 0:
            print("Reference counts", i + 1, "of", len(keys))
    np.savez_compressed(
        dest,
        lock=str(h.get("lock")),
        source=np.array([k[0] for k in keys]),
        scale=np.array([k[1:] for k in keys]),
        **{a: np.stack([i[a] for i in out]) for a in ARRAYS},
    )


def rows(folder):
    train = fit_table(folder)
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        ref = {
            (c, *s): i
            for i, (c, s) in enumerate(zip(f["source"], f["scale"], strict=True))
        }
        b = {k: f[k] for k in ARRAYS}
    with np.load(folder / "counts.npz", allow_pickle=False) as f:
        a = {k: f[k] for k in ARRAYS}
    result = []
    for v in train:
        j = int(v["hist_index"])
        i = ref[key(v)]
        material = {k: h[j] for k, h in a.items()}
        observed = {k: h[i] for k, h in b.items()}
        values = interfaces.compare(material, observed)
        o = {k: v[k] for k in KEYS}
        o.update(
            hist_index=j,
            reference_index=i,
            n_paths=int(material["faces"].sum()),
            n_reference=int(observed["faces"].sum()),
        )
        o.update(geostat.compare(material["spatial"], observed["spatial"]))
        if values is not None:
            for k, c in values.items():
                if k == "by_type":
                    if c is not None:
                        for field, q in zip(("first", "join", "kink"), c):
                            o[field + "_macro"] = q
                else:
                    o[k] = c
            t = interfaces.w1(material["gray"][3:], observed["gray"][3:])
            present = (material["gray"][3:].sum(1) > 0) & (
                observed["gray"][3:].sum(1) > 0
            )
            for k, q, vv in zip(TYPES, t, present):
                if vv:
                    o["gray_" + k] = q
            d = interfaces.w1(material["ray"], observed["ray"])
            ok = (material["ray"].sum(1) > 0) & (observed["ray"].sum(1) > 0)
            for z, (w, flag) in enumerate(zip(d, ok)):
                if flag:
                    o["step_" + str(z + 1)] = w
            if ok.all():
                o["mean_ray"] = d.mean()
            if ok[2:8].all():
                o["outer"] = d[2:8].mean()
            if len(d) >= 16 and ok[8:16].all():
                o["distal"] = d[8:16].mean()
            # W1 for all oil sites marginalised over oil type.
            o["pooled_level"] = float(
                interfaces.w1(material["gray"][3:].sum(0), observed["gray"][3:].sum(0))
            )
            # W1 relative to each non-oil material (sensitivity).
            for k, n in [(1, "rock"), (2, "water")]:
                if material["gray"][k].sum() and observed["gray"][k].sum():
                    o["gray_" + n] = float(
                        interfaces.w1(material["gray"][k], observed["gray"][k])
                    )
        result.append(o)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--root", type=Path, help="rebuild reference counts from these data")
    p.add_argument(
        "--lock", type=Path, help="required to regenerate final reference counts"
    )
    args = p.parse_args()
    folder = args.tables
    if args.root:
        reference(folder, args.root, args.lock)
    values = rows(folder)
    write_csv(folder / "interfaces.csv", values)
    print(
        len(values),
        "histogram sets; no oil paths:",
        sum(not r["n_paths"] for r in values),
    )


if __name__ == "__main__":
    main()
