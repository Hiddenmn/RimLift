"""Tests on artificial arrays only. No paper results are created or written."""

from __future__ import annotations
from collections import Counter, defaultdict
import math
import numpy as np
import pandas as pd
from scipy import stats
from analyze import check_lock, specs, contrasts, matched, CORES
from describe import designs, KEYS, summarize, transfer
from verify_tables import expansion


def adjusted(p):
    # Scalar step-down, independent of the production holm().
    ordered = sorted(range(len(p)), key=p.__getitem__)
    value = 0
    q = [None] * len(p)
    for i, j in enumerate(ordered):
        value = min(1, max(value, (len(p) - i) * p[j]))
        q[j] = value
    return q


def simulate():
    plan = check_lock()
    rng = np.random.default_rng(377)
    rows = []
    for meta, scans, _ in expansion(plan).values():
        for target in scans:
            mode = (
                "same"
                if target == meta["source"]
                else "other"
                if target in CORES
                else "stage"
            )
            vals = dict(zip(KEYS, rng.normal(size=len(KEYS)), strict=True))
            rows.append(dict(**meta, scan=target, mode=mode, **vals))
    x = pd.DataFrame(rows).sample(frac=1, random_state=90)
    assert len(x) == 3696 and Counter(x["mode"]) == dict(
        same=2976, stage=288, other=432
    )
    return x, plan["recipe"]


def run():
    x, r = simulate()
    r["main"]["bootstrap"] = 300
    v, draws, by = contrasts(x, r)
    s = list(specs(r))
    assert (
        len(v) == len(s)
        and len(draws) == sum(t["blocks"] for t in s)
        and len(by) == len(s) * 3
    )
    group = defaultdict(list)
    testing = x[x["mode"] == "same"].set_index(
        ["block", "source", "reader", "n", "arm"]
    )
    for row, tag in zip(v, s, strict=True):
        n = row["n"]
        assert (
            n == tag["blocks"]
            and row["family"] == tag["family"]
            and row["arm"] == tag["arm"]
        )

        def vals(method):
            return [
                math.fsum(
                    testing.at[(i, k, row["reader"], tag["n"], method), tag["metric"]]
                    for k in CORES
                )
                / len(CORES)
                for i in range(n)
            ]

        a, b = vals(row["method"]), vals(row["arm"])
        diff = np.subtract(a, b)
        np.testing.assert_allclose(
            [row["score"], row["control"], row["mean"], row["sd"]],
            [np.mean(a), np.mean(b), diff.mean(), diff.std(ddof=1)],
            atol=1e-13,
        )
        test = stats.ttest_rel(a, b)
        ci = test.confidence_interval(confidence_level=0.95)
        np.testing.assert_allclose(
            [row["t"], row["p"], row["lo"], row["hi"]],
            [test.statistic, test.pvalue, ci.low, ci.high],
            atol=1e-13,
        )
        signs = (
            2
            * sum(math.comb(n, i) for i in range(min(row["win"], row["loss"]) + 1))
            / 2**n
        )
        assert abs(row["sign_p"] - min(1, signs)) < 1e-12
        group[row["family"]].append(row)
    for family in group.values():
        for key in ("p", "sign_p"):
            calc = adjusted([item[key] for item in family])
            np.testing.assert_allclose([item[key + "_holm"] for item in family], calc)
    bad = x.drop(
        x[(x["mode"] == "same") & (x.tag == "transfer") & (x.arm == "graft")].index[0]
    )
    assert len(matched(bad, s[0], True)[0]) == 59
    try:
        matched(bad, s[0], False)
    except ValueError:
        pass
    else:
        raise AssertionError("missing comparison not detected")
    desc = summarize(x, False)
    assert len(desc) == sum(len(t[3]) * 4 for t in designs())
    assert (desc.planned == desc.draws).all()
    for row in v:
        if row["family"] == "typing":
            f = desc[(desc.design == "primary") & (desc.unit == "mean")]
            assert (
                abs(float(f[f.arm == row["arm"]].oil5.iloc[0]) - row["control"]) < 1e-12
            )
    assert len(transfer(x, False)) == 78
    print(
        "Study dimensions, joins, means, confidence limits, signs and Holm families verified."
    )


if __name__ == "__main__":
    run()
