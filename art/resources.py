"""Editable numerical rows for the descriptive controls and the timing study.

The analysis uses only the compact counts, fit records, time measurements and
experiment plans. The plotting code never reads per-pixel training images.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, median
import sys
from cells import BASE, CORES, NAMES, TYPES, Table, num, rows

sys.path.insert(0, str(BASE / "analysis"))
sys.path.insert(0, str(BASE / "robust"))
import collect
import offsite
import timing
import lattice
import fitspace
import tolerance
import grid
import multiplicity
import restrict
import contours
import conditioning

LABELS = {
    "d4": "Measured",
    "layout": "Copy",
    "wide": "Wide copy",
    "fixed": "Fixed mask",
    "redraw": "Redraw",
    "graft": "RimLift",
}


def space_table(space, fits, out, *, proof=False, tables=BASE / "results"):
    """Pool labels inside the specimen; full study only unless making a local proof."""
    m = {c: v for c, n, area, *v in space}
    wall = tolerance.curve(tables)
    table = Table(11)
    arms = ("layout", "redraw", "wide", "graft")

    def counts(part, key):
        f = sum(int(row[part + "_" + k]) for row in key for k in ["water", *TYPES])
        r = sum(int(row[part + "_rock"]) for row in key)
        return f, r

    for c in CORES:
        full = {
            z: {
                int(r["block"]): r
                for r in fits
                if r["arm"] == z
                and r["source"] == c
                and r["n"] == "4"
                and r["reader"] == "u"
            }
            for z in arms
        }
        common = sorted(set.intersection(*(set(full[a]) for a in arms)))
        if not proof:
            assert common == list(range(60))
        assert len(common)
        val = []
        for arm in ("support", *arms):
            part = "support" if arm == "support" else "aux"
            group = full["layout" if part == "support" else arm]
            a, b = counts(part, [group[d] for d in common])
            val.append(100 * a / (a + b))
            if part == "support":
                total = 2 * (a + b)
            else:
                assert total == a + b
        assert val[1] == val[2]
        assert abs(wall[c][0] - m[c][-1]) < 1e-10 and abs(wall[c][-1] - m[c][1]) < 1e-10
        table.row(
            NAMES[c],
            *(num(v) for v in m[c]),
            num(wall[c][10]),
            num(wall[c][25]),
            *(num(val[k]) for k in (0, 1, 3, 4)),
        )
    table.save("sites", out, 3)


def texture_table(data, out):
    t = Table(10)
    for c in [*CORES, None]:
        sub = [r for r in data if c is None or r["source"] == c]
        assert len(sub) == (48 if c is None else 16)
        if c is None:
            t.rule()
        t.row(
            NAMES[c] if c else "Mean",
            *(
                num(mean(r[key + "_" + field] for r in sub), places)
                for field, places in (("flat", 1), ("jump", 3), ("oil5", 2))
                for key in (
                    ("layout", "texture", "graft")
                    if field == "oil5"
                    else ("measured", "nearest", "texture")
                )
            ),
        )
    t.save("texture", out, 4)


def transfer_table(data, normal, out):
    """Destination is called 'source' in the score tables: the U-Net's fit scan."""
    short = Table(7)
    long = Table(10)
    for dest in CORES:
        fixed = [r for r in data if r["source"] == dest]
        measured = [
            r
            for r in normal
            if r["source"] == dest
            and r["mode"] == "same"
            and r["reader"] == "u"
            and r["arm"] == "d4"
            and int(r["n"]) == 4
            and int(r["block"]) < 8
        ]
        assert len(fixed) == 16 and len(measured) == 8
        by_origin = {}
        for origin in CORES:
            if origin == dest:
                by_origin[origin] = "---"
                continue
            sub = [r for r in fixed if r["origin"] == origin]
            assert len(sub) == 8
            for arm in ("graft", "layout"):
                assert sorted(r[arm + "_oil5"] for r in sub) == sorted(
                    r[arm + "_oil5"] for r in fixed if r["origin"] != origin
                )
            by_origin[origin] = num(mean(r["external_oil5"] for r in sub))
            diff = [r["external_oil5"] - r["layout_oil5"] for r in sub]
            long.row(
                NAMES[origin],
                NAMES[dest],
                *(
                    num(mean(r[arm + "_" + score] for r in sub))
                    for score in ("oil", "f1_macro")
                    for arm in ("layout", "graft", "external")
                ),
                num(mean(diff), 2, sign=True),
                sum(v > 0 for v in diff),
            )
        short.row(
            NAMES[dest],
            num(mean(float(r["oil5"]) for r in measured)),
            *(
                num(mean(r[arm + "_oil5"] for r in fixed))
                for arm in ("layout", "graft")
            ),
            *by_origin.values(),
        )
        if dest != CORES[-1]:
            long.rule()
    long.save("external", out, 6)
    short.save("portability", out, 3)


def offset_table(data, out):
    t = Table(9)
    for source in [*CORES, None]:
        sub = [r for r in data if source is None or r["source"] == source]
        assert len(sub) == (24 if source is None else 8)
        if source is None:
            t.rule()
        vals = []
        for mode in ("fixed", "shift"):

            def avg(a):
                return mean(r[mode + "_" + a + "_oil5"] for r in sub)

            vals.extend(num(avg(a)) for a in ("d4", "layout", "graft"))
            vals.append(num(avg("graft") - avg("layout"), sign=True))
        t.row(NAMES[source] if source else "Mean", *vals)
    t.save("offset", out, 4)


def label_table(data, out):
    t = Table(9)
    for kind in (*TYPES, None):
        sub = [r for r in data if not kind or r["profile"] == kind]
        assert len(sub) == (900 if not kind else 180)

        def total(col):
            return sum(int(r[col]) for r in sub)

        if not kind:
            t.rule()
        t.row(
            kind.title() if kind else "All",
            *(f"{total(k):,}" for k in ("eligible", "missing", "recovered")),
            f"{total('native'):,}",
            *(
                num(100 * total(k) / total("native"))
                for k in ("support", "layout", "union")
            ),
            num(100 * total("all_visible") / total("eligible")),
        )
    t.save("lattice", out, 6)


def cost_table(data, out, scores):
    t = Table(10)
    pairs = {(c, b) for c in CORES for b in range(8)}
    for arm, reader in [*timing.OPS]:
        g = [r for r in data if r["arm"] == arm and r["reader"] == reader]
        assert len(g) == 3 and len({r["source"] for r in g}) == 3
        assert len({(r["params"], r["gen_params"], r["steps"]) for r in g}) == 1
        pool = [
            r
            for r in scores
            if r["mode"] == "same"
            and r["arm"] == arm
            and r["reader"] == reader
            and int(r["block"]) < 8
            and int(r["n"]) == 4
        ]
        assert len(pool) == len(pairs)
        assert {(r["source"], int(r["block"])) for r in pool} == pairs
        if reader == "long" and arm == "d4":
            t.rule()

        def med(field, digits=1):
            return num(median(float(r[field]) for r in g), digits)

        def peak(field):
            return num(max(float(r[field]) for r in g), 0)

        t.row(
            LABELS[arm],
            g[0]["steps"],
            f"{int(g[0]['gen_params']):,}" if int(g[0]["gen_params"]) else "---",
            med("gen_s") if int(g[0]["gen_params"]) else "---",
            med("draw_s", 2) if arm != "d4" else "---",
            med("reader_s"),
            med("total_s"),
            peak("synth_MB") if int(g[0]["gen_params"]) else "---",
            peak("reader_MB"),
            num(mean(float(r["oil5"]) for r in pool)),
        )
    t.save("cost", out, len(timing.OPS))


def repeat_table(data, out):
    t = Table(9)
    assert len(data) == 24
    for key, method, layouts, per in [
        ("copy4", "Copy", 4, 1),
        ("draw4", "RimLift", 4, 1),
        ("twice", "RimLift", 4, 2),
        ("copy8", "Copy", 8, 1),
        ("draw8", "RimLift", 8, 1),
    ]:
        if key == "copy8":
            t.rule()

        def average(metric, core=None):
            q = [
                r[key + "_" + metric]
                for r in data
                if core is None or r["source"] == core
            ]
            assert len(q) == (24 if core is None else 8)
            return num(mean(q))

        t.row(
            method,
            layouts,
            per,
            *(average("oil5", k) for k in CORES),
            average("oil5"),
            average("oil"),
            average("f1_macro"),
        )
    t.save("repeat", out, 5)


def contour_table(data, out):
    contours.verify(data)
    q = rows(data, "contours")
    t = Table(12)
    for c in CORES:
        for i, k in enumerate(TYPES):
            vals = []
            for f in ("support", "layout"):
                r = [
                    x
                    for x in q
                    if x["field"] == f and x["source"] == c and x["profile"] == k
                ]
                assert len(r) == 60

                def total(key):
                    return sum(int(x[key]) for x in r)

                n = total("n")
                assert n > 0 and total("mixed") == total("differ")
                vals.extend([f"{n:,}", num(100 * total("mixed") / n)])
                if f == "layout":
                    assert total("linked") == 0
                    vals.append(num(100 * total("changed") / total("faces"), 3))
                vals.extend(num(100 * total(z) / n) for z in ["lost", "split"])
                if f == "support":
                    vals.append(num(100 * total("linked") / n))
            t.row(NAMES[c] if i == 0 else "", k.capitalize(), *vals)
        if c != CORES[-1]:
            t.rule()
    t.save("contours", out, 15)


def intervention_table(data, out, *, chain=None):
    t = Table(9)
    assert len(data) == 24
    order = [
        ("graft", "RimLift"),
        ("dominant", "Uniform rim"),
        ("local_q", r"Oil-only update"),
        ("terminal", "Last step only"),
    ]
    if chain is not None:
        base = rows(chain, "scores")
        validation = {r["item"]: r for r in rows(chain, "interfaces")}
        one = {
            (r["source"], int(r["block"])): r
            for r in base
            if r["mode"] == "same"
            and r["n"] == "4"
            and r["arm"] == "graft_mean"
            and int(r["block"]) < 8
            and r["reader"] == "u"
        }
        assert len(one) == 24
        for block in data:
            row = one[block["source"], block["block"]]
            v = validation[row["item"]]
            block["regress"] = {
                **{k: float(row[k]) for k in ("oil5", "oil", "f1_macro")},
                **{k: float(v[k]) for k in ("first", "join")},
            }
        order = [
            ("regress", "Regression"),
            ("ddim01", "1"),
            ("ddim05", "5"),
            ("ddim10", "10"),
            ("graft", "20"),
            ("ddim40", "40"),
        ]
    for key, name in order:
        if key in ("dominant", "ddim01"):
            t.rule()

        def average(metric, core=None, d=2):
            q = [r[key][metric] for r in data if core is None or r["source"] == core]
            assert len(q) == (24 if core is None else 8)
            return num(mean(q), d)

        t.row(
            name,
            *(average("oil5", c) for c in CORES),
            average("oil5"),
            average("oil"),
            average("f1_macro"),
            average("first", d=4),
            average("join", d=4),
        )
    t.save("chain" if chain is not None else "interventions", out, len(order))


def condition_table(data, out):
    t = Table(10)
    metrics = conditioning.contrasts(data)
    for j, (r, b) in enumerate(
        [("No", "No"), ("Yes", "No"), ("No", "Yes"), ("Yes", "Yes")]
    ):

        def average(field, digits=2):
            return num(data[field][:, :, j].mean(), digits)

        t.row(
            r,
            b,
            *(num(v) for v in data["oil5"][:, :, j].mean(0)),
            average("oil5"),
            average("oil"),
            average("f1_macro"),
            average("faces_tv"),
            average("gray", 4),
        )
    t.save("factor", out, 4)
    q = Table(6)
    for key, label in zip(
        conditioning.EFFECTS,
        ["Both vs neither", "Rim with levels", "Levels with rim", "Interaction"],
        strict=True,
    ):
        v = metrics[key]
        fmt = lambda z: num(z, 2, True)
        q.row(
            label,
            *(fmt(z) for z in v["per_rock"]),
            fmt(v["mean"]),
            "[" + fmt(v["lo"]) + ", " + fmt(v["hi"]) + "]",
        )
    q.save("conditional", out, 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, default=BASE / "derived" / "tab")
    p.add_argument(
        "--only",
        choices=(
            "texture",
            "portability",
            "offset",
            "lattice",
            "cost",
            "sites",
            "repeat",
            "contours",
            "interventions",
            "chain",
            "factor",
        ),
    )
    a = p.parse_args()
    if not a.only or a.only == "sites":
        space_table(
            fitspace.check(a.tables), rows(a.tables, "fits"), a.out, tables=a.tables
        )
    if not a.only or a.only == "texture":
        texture_table(collect.verify(a.tables), a.out)
    if not a.only or a.only == "portability":
        transfer_table(offsite.verify(a.tables), rows(a.tables, "scores"), a.out)
    if not a.only or a.only == "lattice":
        label_table(lattice.check(a.tables), a.out)
    if not a.only or a.only == "offset":
        offset_table(grid.verify(a.tables), a.out)
    if not a.only or a.only == "repeat":
        repeat_table(multiplicity.verify(a.tables), a.out)
    if not a.only or a.only == "contours":
        contour_table(a.tables, a.out)
    if not a.only or a.only == "interventions":
        intervention_table(restrict.verify(a.tables), a.out)
    if not a.only or a.only == "chain":
        intervention_table(restrict.verify(a.tables, True), a.out, chain=a.tables)
    if not a.only or a.only == "factor":
        condition_table(conditioning.verify(a.tables), a.out)
    if not a.only or a.only == "cost":
        cost_table(timing.check(a.tables), a.out, rows(a.tables, "scores"))
