"""Keep the training trajectory, independently verifiable after model fitting.

Integer exposure counts describe the labels that entered the loss, after
all crops and online transforms. One row = one update. The second float
is the gradient norm measured before clipping.
"""

from __future__ import annotations
import argparse
import hashlib
import numpy as np
from pathlib import Path
from metrics import BASE, read, write_csv, LABELS
from verify_tables import load_csv


def export(runs, folder):
    ref = load_csv(folder / "fits.csv")
    total = sum(int(t["steps"]) for t in ref)
    pixels = np.empty((total, 8), dtype="<i4")
    fit = np.empty((total, 2), dtype="<f4")
    index = []
    i = 0
    for t in ref:
        item = t["item"]
        n = int(t["steps"])
        j = i + n
        job = runs / "runs" / item
        r = read(job / "result.json")
        if r["job"]["key"] != item or r["model"] != t["reader_digest"]:
            raise ValueError(item)
        f = job / "counts.npz"
        if hashlib.sha256(f.read_bytes()).hexdigest() != r["files"][f.name]:
            raise ValueError(f)
        with np.load(f, allow_pickle=False) as a:
            pixels[i:j] = a["exposure"]
            fit[i:j] = a["loss"]
            np.testing.assert_array_equal(pixels[i:j], a["exposure"])
            np.testing.assert_array_equal(fit[i:j], a["loss"])
        index.append(dict(item=item, start=i, steps=n))
        i = j
    assert i == total
    np.savez_compressed(folder / "learning.npz", exposure=pixels, trace=fit)
    write_csv(folder / "learning.csv", index)


def validate(folder):
    f = load_csv(folder / "fits.csv")
    ix = load_csv(folder / "learning.csv")
    with np.load(folder / "learning.npz", allow_pickle=False) as pack:
        p = pack["exposure"]
        v = pack["trace"]
    if (
        p.dtype.kind != "i"
        or (p < 0).any()
        or not np.isfinite(v).all()
        or (v < 0).any()
    ):
        raise ValueError("invalid trajectory")
    n = sum(int(t["steps"]) for t in f)
    if p.shape != (n, 8) or v.shape != (n, 2):
        raise ValueError("missing step")
    seen = {}
    i = 0
    for t, z in zip(f, ix, strict=True):
        item = t["item"]
        steps = int(t["steps"])
        assert item == z["item"] and steps == int(z["steps"]) and i == int(z["start"])
        j = i + steps
        x = p[i:j]
        qty = [int(t["seen_" + k]) for k in LABELS]
        np.testing.assert_array_equal(x.sum(axis=0), qty)
        assert np.all(x.sum(1) == 6 * 160 * 160)
        sig = hashlib.sha256(x[:, 3:].astype("<i4").tobytes()).hexdigest()
        assert sig == t["seen_oil_by_step_sha"]
        if t.get("placement"):
            key = (item.split("/")[0], t["placement"], t["reader"])
            prev = seen.setdefault(key, i)
            np.testing.assert_array_equal(x[:, 3:], p[prev : prev + steps, 3:])
        i = j
    assert i == n
    print(
        "Verified",
        len(ix),
        "training timelines;",
        n,
        "updates and",
        len(seen),
        "template-reader matches.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, help="build the shared tables from local jobs")
    p.add_argument("--tables", type=Path, default=BASE / "results")
    args = p.parse_args()
    if args.runs:
        export(args.runs, args.tables)
    validate(args.tables)
