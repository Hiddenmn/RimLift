"""Construct the balanced reporting tables without selecting a checkpoint.

'mean' for each design is the arithmetic mean across complete draws and
source rocks. Blank cells are undefined, not zero. Generalisation paths
are tabulated one at a time. The additional deletion analyses are
descriptive and reuse predictions, not independent tests.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import BASE, CORES, data, analyze
from metrics import TYPES, LABELS, ref_scores


MAIN = ("d4", "fixed", "layout", "wide", "redraw", "graft")
THREE = ("d4", "layout", "graft")
FOUR = ("layout", "wide", "redraw", "graft")
EXTRA = (
    "strong",
    "balance",
    "medaug",
    "cutmix",
    "classmix",
    "paste",
    "seal",
    "additive",
    "attenuate",
    "epsilon",
    "bits",
    "sequence",
    "material",
    "material_placed",
    "screen",
    "blur",
)
ABLATE = (
    "graft_mean",
    "graft_orth",
    "graft_oil",
    "graft_free",
    "graft_pixel",
    "graft_static",
    "fiber",
    "graft_all",
    "graft_drift",
    "graft_post",
)
KEYS = (
    "oil5",
    "oil",
    "all8",
    "f1_macro",
    "type_accuracy",
    "profile_tv",
    "abs_area_pp",
    "abs_fluid_pp",
    "abs_oil_bias",
    "error_presence",
    "error_wrong",
    "error_all_first",
    "error_all_second",
    "error_all_beyond",
    "first",
    "join",
    "kink",
    "outer",
    "distal",
    "gray",
    "faces_tv",
    "rho_mae",
    "tube_mae",
)


def designs():
    for label, arms, count in [
        ("primary", MAIN, 60),
        ("alternatives", (*MAIN, *EXTRA), 10),
        ("mechanism", (*MAIN, *ABLATE), 16),
        ("load", (*MAIN, *(a + "_x4" for a in FOUR)), 12),
        (
            "tuning",
            (
                *MAIN,
                "layout_x1",
                "graft_x1",
                "layout_b0",
                "graft_b0",
                "graft_crop",
                "graft_w4",
                "graft_w16",
                *(a + "_x4" for a in FOUR),
            ),
            8,
        ),
    ]:
        yield label, 4, "u", arms, count
    for labels in (1, 2, 4, 8, 16):
        yield "labels", labels, "u", THREE, 8
    for v in ("u", "long", "native", "res", "mobile", "fade"):
        yield "reader", 4, v, THREE if v != "fade" else THREE[1:], 8


def reports(x):
    # The CT scale named 'unit' in fits.csv is not the summary stratum.
    x = x.rename(columns={"unit": "ct_unit"}).copy()

    def rate(prefix, names):
        return x[[prefix + "_" + k for k in names]].sum(axis=1, min_count=len(names))

    for col in ["seen", "support", "aux"]:
        if col + "_film" not in x:
            continue
        x[col + "_oil_pct"] = 100 * rate(col, TYPES) / rate(col, LABELS)
    x["seen_ratio"] = x["seen_oil_pct"] / x["support_oil_pct"]
    x["aux_ratio"] = (
        x["aux_oil_pct"] / x["support_oil_pct"] if "aux_oil_pct" in x else np.nan
    )
    return x


def numfields(x):
    skip = ("block", "seed", "n", "hist_index", "reference_index", "start")
    return [k for k in x.select_dtypes(include="number") if k not in skip]


def complete(x, labels, reader, arms, count, partial):
    u = x[
        (x["mode"] == "same")
        & (x.n == labels)
        & (x.reader == reader)
        & (x.block < count)
        & x.arm.isin(arms)
    ]
    if u.duplicated(["block", "arm", "source"]).any():
        raise ValueError("expected a single outcome in each cell")
    tally = u.groupby("block").size()
    ok = tally.index[tally == len(arms) * len(CORES)]
    if not partial and sorted(ok) != list(range(count)):
        raise ValueError(f"expected {count} draws for {(labels, reader, arms)}")
    return u[u.block.isin(ok)]


def summarize(x, partial):
    rows = []
    fields = numfields(x)
    for kind, n, reader, arms, blocks in designs():
        sub = complete(x, n, reader, arms, blocks, partial)
        if sub.empty:
            continue
        for arm in arms:
            w = sub[sub.arm == arm]
            assert w.seed.notna().all()
            for unit in ["mean", *CORES]:
                trial = w if unit == "mean" else w[w.source == unit]
                by = trial.groupby("block")[fields].mean()
                values = trial[fields].mean(skipna=False)
                # If a diagnostic was not measured for every member of the
                # design, do not silently change the set of contributing rocks.
                for k in KEYS:
                    if k in values and np.isfinite(values[k]):
                        values[k + "_sd"] = by[k].std(ddof=1)
                rows.append(
                    dict(
                        design=kind,
                        n=n,
                        reader=reader,
                        arm=arm,
                        unit=unit,
                        draws=len(by),
                        planned=blocks,
                        **values.to_dict(),
                    )
                )
    return pd.DataFrame(rows)


def transfer(x, partial):
    sub = x[(x.n == 4) & (x.block < 12) & (x.reader == "u") & x.arm.isin(MAIN)]
    fields = numfields(sub)
    rows = []
    for (s, t), v in sub.groupby(["source", "scan"]):
        ids = v.groupby("block").size()
        use = ids.index[ids == len(MAIN)]
        if not partial and sorted(use) != list(range(12)):
            raise ValueError("missing transmission")
        if not len(use):
            continue
        for a in MAIN:
            r = v[(v.arm == a) & v.block.isin(use)]
            assert len(r) == len(use)
            values = r[fields].mean(skipna=False).to_dict()
            rows.append(
                dict(
                    source=s,
                    scan=t,
                    mode=r["mode"].iloc[0],
                    arm=a,
                    draws=len(r),
                    **values,
                    **{
                        k + "_sd": r[k].std(ddof=1)
                        for k in ("oil5", "oil", "f1_macro", "profile_tv")
                    },
                )
            )
    if not partial and len(rows) != 13 * len(MAIN):
        raise ValueError("expected 3+6+4 ordered paths")
    return pd.DataFrame(rows)


def quarters(folder, x, partial):
    """Remove one of four adjacent sets of 14 slices and re-pool all counts."""
    sub = complete(x, 4, "u", MAIN, 60, partial)
    if not len(sub):
        return pd.DataFrame()
    with np.load(folder / "counts.npz", allow_pickle=False) as f:
        arr = f["sections"]
    raw = []
    for j in sub.itertuples():
        h = arr[j.start : j.start + j.planes]
        assert len(h) == 56 and np.all(np.diff(h[:, 0]) == 1)
        for zone in range(4):
            keep = np.arange(56) // 14 != zone
            m = h[keep, 1:65].reshape(42, 8, 8)
            u = h[keep, 65:].reshape(42, 5, 3)
            v = ref_scores(m, u)
            raw.append(
                dict(
                    source=j.source,
                    arm=j.arm,
                    block=j.block,
                    quarter=zone + 1,
                    lower=h[~keep, 0][0],
                    upper=h[~keep, 0][-1],
                    oil5=v["oil5"],
                    oil=v["oil"],
                    f1_macro=v["f1_macro"],
                )
            )
    df = pd.DataFrame(raw)
    return df.groupby(
        ["source", "arm", "quarter", "lower", "upper"], as_index=False
    ).agg(
        draws=("block", "size"),
        oil5=("oil5", "mean"),
        oil=("oil", "mean"),
        f1_macro=("f1_macro", "mean"),
    )


def run(folder, partial=False):
    analyze(folder, partial)
    x = reports(data(folder))
    for name, df in [
        ("summary", summarize(x, partial)),
        ("transfer", transfer(x, partial)),
        ("depth", quarters(folder, x, partial)),
    ]:
        if len(df):
            df.to_csv(folder / (name + ".csv"), index=False, lineterminator="\n")
            print(name, len(df), "lines")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument(
        "--preview",
        action="store_true",
        help="allow incomplete data, never test hypotheses",
    )
    args = p.parse_args()
    run(args.tables, args.preview)
