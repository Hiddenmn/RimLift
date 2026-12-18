"""Coordinates of all the microscopic views and paired donor measurements.

Refresh views.json with --fields after running fields, trajectory and reuse.
It records native coordinates and content fingerprints but includes no CT.
Numerical tables require only the public results, not the source volumes.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from cells import BASE, CORES, NAMES, Table, num, rows
from design import arrays, load_json


def metadata(fields, root, cores):
    tag = load_json(BASE / "code" / "lock.json")["id"]
    info = {}
    for c in cores:
        field, view = arrays(fields / c, "fields")
        repeats, reuse = arrays(fields / c, "reuse")
        assert tag == view["lock"] == reuse["tag"]
        assert c == reuse["source"] == view["scan"]
        assert view["host"] == reuse["host"]
        assert view["window"] == reuse["window"]
        assert view["stage"] == "completed"
        assert view["episode"]["draw"] == 0
        assert view["observed"] == view["boxes"]["test"]["section"]
        assert view["host"] == view["boxes"]["aux"]["section"]
        shown = {}
        truth = field["test_truth"]
        for method, h in view["models"].items():
            q = field["test_" + method]
            cm = np.bincount(
                (truth.ravel().astype(int) * 8 + q.ravel()), minlength=64
            ).reshape(8, 8)
            r = cm.sum(axis=1)
            k = np.flatnonzero(r[3:]) + 3
            predicted = cm.sum(axis=0)
            hit = np.diag(cm)
            s = 100 * np.mean(hit[k] / (r + predicted - hit)[k])
            shown[method] = dict(classes=k.tolist(), mIoU=float(s), counts=cm.tolist())
        # Where the same rearrangement moves labels in the training field.
        y = field["aux_host_y"]
        placed = field["aux_layout_y"]
        before = y >= 3
        after = placed >= 3
        emptied = before & ~after
        assert before.shape == after.shape == (256, 256)
        assert np.array_equal(field["aux_fixed_y"], y)
        changes = {
            "before": int(before.sum()),
            "after": int(after.sum()),
            "overlap": int((before & after).sum()),
            "from_rock": int(((y == 1) & after).sum()),
            "from_water": int(((y == 2) & after).sum()),
            "removed": int(emptied.sum()),
        }
        for arm in ("layout", "wide", "redraw", "graft"):
            v = field["aux_" + arm + "_y"]
            np.testing.assert_array_equal(v >= 3, after)
            np.testing.assert_array_equal(v[after], placed[after])
            assert np.isin(v[emptied], (1, 2)).all()
            changes[arm] = int((v[emptied] == 1).sum())
        info[c] = dict(
            fields=view,
            reuse=reuse,
            displayed_section_crops=shown,
            displayed_training_pixels=changes,
        )
        if c == "B":
            _, flow = arrays(fields / c, "flow")
            assert flow["views"] == view["models"]["graft"]["views"][:2]
            assert flow["lock"] == tag
            assert all(
                view["boxes"]["flow"][k] == v for k, v in flow["location"].items()
            )
            info[c]["trajectory"] = flow
        oil = repeats["donor"] >= 3
        assert oil.sum() == reuse["area"] and oil.shape == (64, 64)
        print(c, view["host"], view["observed"], reuse["class"], reuse["scan"])
    path = root / "views.json"
    path.write_text(
        json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def combine(root, out, cores):
    info = load_json(root / "views.json")
    lift = rows(root, "levels")
    index = {
        (r["source"], r["method"]): r for r in rows(root, "reuse") if r["kind"] == "all"
    }
    t = Table(7)
    moves = Table(10)
    u = Table(8)
    m = Table(8)
    for c in cores:
        view = info[c]["fields"]
        aux = view["boxes"]["aux"]
        test = view["boxes"]["test"]

        def loc(v):
            return v["section"].split("/")[1], "({row}, {col})".format(**v)

        t.row(NAMES[c], *loc(aux), *loc(test), *map(num, view["window"]))
        q = info[c]["displayed_training_pixels"]
        assert q["layout"] == q["redraw"]
        assert q["before"] == q["overlap"] + q["removed"]
        assert q["after"] == q["overlap"] + q["from_rock"] + q["from_water"]
        assert max(q[z] for z in ("layout", "wide", "graft")) <= q["removed"]
        moves.row(
            NAMES[c],
            *(
                f"{q[k]:,}"
                for k in (
                    "before",
                    "after",
                    "overlap",
                    "from_rock",
                    "from_water",
                    "removed",
                    "layout",
                    "wide",
                    "graft",
                )
            ),
        )
        a = index[c, "layout"]
        for method in ("layout", "wide", "graft_pixel"):
            b = index[c, method]
            assert float(b["rms_sites"]) == float(b["rms_faces"]) == 0
        for method in ("redraw", "graft_free", "graft"):
            b = index[c, method]
            assert b["distinct_faces"] == a["distinct_faces"] and b["uses"] == a["uses"]
        methods = ("redraw", "graft")
        u.row(
            NAMES[c],
            *(num(a[k], 0) for k in ["donors", "uses", "distinct_faces"]),
            *(
                num(index[c, k]["rms_" + item], 3)
                for item in ("sites", "faces")
                for k in methods
            ),
        )
        v = [d for d in lift if d["source"] == c]
        assert len(v) == 2

        def total(k):
            return sum(float(r[k]) for r in v)

        def avg(k, w):
            return sum(float(r[k]) * float(r[w]) for r in v) / total(w)

        for r in v:
            assert (
                max(float(r[k]) for k in ("lift_contour_peak", "lift_band_peak")) < 2e-6
            )
            assert (
                max(
                    float(r[k])
                    for k in (
                        "single_level_peak",
                        "pooled_level_peak",
                        "post_band_peak",
                    )
                )
                < 2e-5
            )
        m.row(
            NAMES[c],
            *(num(total(k), 0) for k in ("profiles", "grouped", "bands", "faces")),
            num(avg("free_band_abs", "bands"), 4),
            num(avg("orth_contour_abs", "faces"), 4),
            num(avg("grouped_mean_abs", "grouped"), 4),
        )
    for z, label in [(t, "positions"), (moves, "moves"), (u, "dispersion"), (m, "levels")]:
        z.save(label, out, len(cores))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, default=BASE / "derived" / "tab")
    p.add_argument("--fields", type=Path)
    p.add_argument("--cores", default=CORES)
    args = p.parse_args()
    if args.cores != CORES and (
        args.tables.resolve() == BASE / "results"
        or args.out.resolve() == BASE.parent / "paper" / "tab"
    ):
        p.error("partial display tables may not replace complete results")
    if args.fields:
        metadata(args.fields, args.tables, args.cores)
    combine(args.tables, args.out, args.cores)
