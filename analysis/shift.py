"""Describe the intensity scale in frozen-reader transfers, without refitting.

This diagnostic uses native individual intensities before spatial pooling.
Each percentage pools a fixed test stack and then averages over training
draws. The source scale and the target counts are already in the release.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from metrics import BASE, read, write_csv, cohort
from verify_tables import load_csv, check_lock

ARMS = ("d4", "fixed", "layout", "wide", "redraw", "graft")
PHASES = ("exterior", "rock", "water", "oil")


def median(space, hist):
    cs = hist.cumsum()
    n = int(cs[-1])
    if n == 0:
        raise ValueError("no pixels")
    return 0.5 * (
        float(space[cs.searchsorted((n + 1) // 2)])
        + float(space[cs.searchsorted(1 + n // 2)])
    )


def inputs(folder):
    rows = load_csv(folder / "stacks.csv")
    with np.load(folder / "intensities.npz", allow_pickle=False) as f:
        assert {r["role"] + "_" + r["scan"] for r in rows} == set(f.files)
        out = {}
        for r in rows:
            x = f[r["role"] + "_" + r["scan"]]
            n = 1 << int(r["bits"])
            assert x.shape == (4, n) and x.dtype.kind in "iu" and (x >= 0).all()
            assert int(x.sum()) == int(r["pixels"])
            for phase, h in zip(PHASES, x, strict=True):
                assert int(h.sum()) == int(r[phase])
                if phase != "exterior":
                    assert median(np.arange(n), h) == float(r["median_" + phase])
            if r["role"] == "evaluation":
                out[r["scan"]] = x
        assert set(out) == set(cohort.SCANS)
    return out


def scale_fields(x, fit):
    n = x.shape[1]
    intensity = np.arange(n, dtype=np.float32) / (n - 1)
    norm = (intensity - float(fit["rock"])) / float(fit["unit"])
    level = np.clip(norm, -4.0, 4.0)

    def pct(mask, row):
        return float(row[mask].sum()) * 100 / row.sum()

    oil = x[3]
    return dict(
        rock_level=median(level, x[1]),
        water_level=median(level, x[2]),
        oil_level=median(level, oil),
        oil_at_low=pct(level == -4, oil),
        oil_at_high=pct(level == 4, oil),
        low=pct(level == -4, x[1:].sum(0)),
        high=pct(level == 4, x[1:].sum(0)),
    )


def check(folder):
    hist = inputs(folder)
    spec = check_lock()
    run = read(folder / "run.json")
    if run["partial"] or not run["final"] or spec["id"] != run["lock"]:
        raise ValueError("Expected the complete study")
    (group,) = [g for g in spec["recipe"]["groups"] if g["tag"] == "transfer"]
    n = group["stop"]
    assert n == 12 and set(group["arms"]) == set(ARMS)
    fits = {r["item"]: r for r in load_csv(folder / "fits.csv")}
    values = defaultdict(dict)
    for r in load_csv(folder / "scores.csv"):
        if (
            int(r["block"]) >= n
            or r["reader"] != "u"
            or int(r["n"]) != 4
            or r["arm"] not in ARMS
        ):
            continue
        k = (r["source"], r["scan"], int(r["block"]))
        if r["arm"] in values[k]:
            raise ValueError(k)
        values[k][r["arm"]] = r
    result = []
    with np.load(folder / "counts.npz", allow_pickle=False) as f:
        cm = f["sections"][:, 1:65].reshape(-1, 8, 8)
    for source in cohort.CORES:
        for target in [*cohort.CORES, *cohort.TRANSFER[source]]:
            for j in range(n):
                current = values.pop((source, target, j))
                assert set(current) == set(ARMS)
                fit = fits[current["d4"]["item"]]
                x = hist[target]
                z = dict(source=source, scan=target, block=j, **scale_fields(x, fit))
                for arm in ARMS:
                    r = current[arm]
                    other = fits[r["item"]]
                    assert all(
                        fit[s] == other[s]
                        for s in ["unit", "rock", "polarity", "training_digest", "seed"]
                    )
                    a = int(r["start"])
                    counts = cm[a : a + int(r["planes"])].sum(0)
                    truth = counts.sum(1)
                    np.testing.assert_array_equal(
                        [*truth[:3], truth[3:].sum()], x.sum(1)
                    )
                    tp = counts[3:, 3:].sum()
                    actual = truth[3:].sum()
                    found = counts[:, 3:].sum()
                    assert np.isclose(100 * tp / (actual + found - tp), float(r["oil"]))
                    z[arm + "_oil_recall"] = 100.0 * tp / actual
                    z[arm + "_oil_to_rock"] = 100.0 * counts[3:, 1].sum() / actual
                    z[arm + "_oil_to_water"] = 100.0 * counts[3:, 2].sum() / actual
                result.append(z)
    if values or len(result) != 13 * n:
        raise ValueError("incomplete grid")
    write_csv(folder / "shift.csv", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path, default=BASE / "results")
    ap.add_argument("--check-hist", action="store_true")
    a = ap.parse_args()
    if a.check_hist:
        print("Native intensity histograms:", ", ".join(inputs(a.tables)))
    else:
        out = check(a.tables)
        for pair in dict.fromkeys((r["source"], r["scan"]) for r in out):
            rows = [r for r in out if (r["source"], r["scan"]) == pair]
            keys = [
                "rock_level",
                "water_level",
                "oil_level",
                "oil_at_low",
                "oil_at_high",
                "graft_oil_recall",
            ]
            print(
                " -> ".join(pair),
                *(f"{k}={np.mean([r[k] for r in rows]):.3f}" for k in keys),
            )
