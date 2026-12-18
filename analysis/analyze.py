"""Run the paired comparisons from the study recipe; one observation per draw.

Inputs are disjoint fitted networks. A block includes one sample of sections
and matched random seeds from each of P, B and W. All randomness reflected
by the intervals comes from the training protocol, not the sampling of rocks.
"""

from __future__ import annotations
from collections import defaultdict
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from verify_tables import BASE, check_tables, check_lock
from metrics import read, write_csv
from inference_stats import holm, paired
from cohort import CORES


def data(folder):
    """One row per evaluation. Columns from training refer to its source."""

    def csv(name):
        return pd.read_csv(
            folder / name, float_precision="round_trip", low_memory=False
        )

    scores = csv("scores.csv")
    for name in ["fits.csv", "interfaces.csv"]:
        other = csv(name)
        new = [k for k in other if k not in scores.columns]
        scores = scores.merge(
            other[["item"] + new],
            on="item",
            how="left",
            validate="many_to_one",
            sort=False,
        )
    if scores[["item", "scan"]].duplicated().any():
        raise ValueError("duplicate evaluation")
    return scores


def specs(recipe):
    """Expand the signed comparisons without inferring them from completed jobs."""
    for spec in recipe["families"]:
        f = dict(spec)
        name = f.pop("name")
        for c in f.pop("contrasts"):
            yield dict(family=name, arm=c, **f)
    for spec in recipe["secondary"]["diagnostic"]:
        yield dict(family="diagnostic", **spec)


def matched(x, spec, partial=False):
    """Match complete draws. Return row identifiers as well as both input arrays."""
    n = spec["blocks"]
    name = spec["metric"]
    cut = (
        (x["mode"] == "same")
        & (x.n == spec["n"])
        & (x.reader == spec["reader"])
        & (x.block < n)
    )
    levels = [spec["method"], spec["arm"]]
    ix = pd.MultiIndex.from_product([range(n), list(CORES)], names=["block", "source"])
    if name not in x.columns:
        if partial:
            return [], None, None
        raise KeyError(name)
    two = x.loc[cut & x.arm.isin(levels)].pivot(
        index=["block", "source"], columns="arm", values=name
    )
    v = (
        two.reindex(index=ix, columns=levels)
        .to_numpy(dtype=float)
        .reshape(n, len(CORES), 2)
    )
    ok = np.isfinite(v).all(axis=(1, 2))
    if not partial and not ok.all():
        raise ValueError(
            f"Missing scores for {name} in {spec}: {two[two.isna().any(axis=1)]}"
        )
    return np.flatnonzero(ok), v[ok, :, 0], v[ok, :, 1]


def contrasts(x, recipe, preview=False):
    cfg = recipe["main"]
    families = defaultdict(list)
    draws = []
    specimens = []
    for s in specs(recipe):
        use, a, b = matched(x, s, preview)
        tag = dict(
            family=s["family"],
            reader=s["reader"],
            labels=s["n"],
            method=s["method"],
            arm=s["arm"],
            metric=s["metric"],
            direction=s["change"],
            planned=s["blocks"],
        )
        if not len(use):
            continue
        d = a - b
        for k, aa, bb in zip(use, a, b, strict=True):
            draws.append(
                dict(
                    **tag,
                    block=k,
                    score=aa.mean(),
                    control=bb.mean(),
                    delta=(aa - bb).mean(),
                    **dict(zip(CORES, aa - bb, strict=True)),
                )
            )
        for j, c in enumerate(CORES):
            specimens.append(
                dict(
                    **tag,
                    source=c,
                    n=len(use),
                    score=a[:, j].mean(),
                    control=b[:, j].mean(),
                    mean=d[:, j].mean(),
                    win=int((d[:, j] > 0).sum()),
                    tie=int((d[:, j] == 0).sum()),
                )
            )
        if preview:
            info = dict(mean=d.mean(), n=len(use))
        else:
            info = paired(a, b, bootstrap=cfg["bootstrap"], seed=cfg["seed"])
            np.testing.assert_allclose(info.pop("delta"), d.mean(axis=1))
            np.testing.assert_allclose(info.pop("core"), d.mean(axis=0))
        result = dict(
            **tag,
            score=a.mean(),
            control=b.mean(),
            **info,
            **dict(zip(CORES, d.mean(0), strict=True)),
        )
        families[s["family"]].append(result)
    output = []
    for family, rows in families.items():
        if not preview:
            for field in ("p", "sign_p"):
                adj = holm([r[field] for r in rows])
                for v, r in zip(adj, rows, strict=True):
                    r[field + "_holm"] = v
                    r[field + "_holm_reject"] = int(v <= cfg["alpha"])
        output.extend(rows)
    return output, draws, specimens


def analyze(folder, preview=False, verify=True):
    run = (
        check_tables(folder, require_final=not preview)
        if verify
        else read(folder / "run.json")
    )
    if not run["final"] or (run["partial"] and not preview):
        raise ValueError("Expected counts from the study")
    recipe = check_lock()["recipe"]
    if run["recipe"] != recipe:
        raise ValueError("unexpected protocol")
    results = contrasts(data(folder), recipe, preview)
    for csv, rows in zip(["contrasts", "differences", "by_core"], results, strict=True):
        if rows:
            write_csv(folder / (csv + ".csv"), rows)
    if not preview:
        assert len(results[0]) == sum(1 for _ in specs(recipe))
    print(
        "Paired contrasts:",
        len(results[0]),
        "| block-level differences:",
        len(results[1]),
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument(
        "--preview",
        action="store_true",
        help="draft inputs only: omit tests and intervals",
    )
    args = p.parse_args()
    analyze(args.tables, args.preview)
