"""Define windows by reference labels, never by reader scores or predicted images.

The default derives private plot arrays from the locked first four-section
jobs. --select needs only prepared scans and masks. --plan adds the
recomputed layout, condition and contact bands before any CT generation.
Temporary arrays contain source material. Keep them with the input data.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import csv
import os
import sys
import numpy as np
import cv2

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import canvas
import cohort
import corpus
import graft
import learner
import storefront as st
from bridge import tube

MAIN = ("d4", "fixed", "layout", "wide", "redraw", "graft")


def summed(x):
    a = cv2.integral(x.astype("u1"), sdepth=cv2.CV_32S)

    def count(r, c, h, w):
        return a[r + h, c + w] - a[r, c + w] - a[r + h, c] + a[r, c]

    return count


def window(labels, side, host=None):
    """Top left in integer row,column coordinates; all corner pixels included."""
    h, w = labels.shape
    r, c = np.mgrid[0 : h - side + 1 : 16, 0 : w - side + 1 : 16].reshape(2, -1)
    valid = summed(labels == 0)(r, c, side, side) == 0
    r, c = r[valid], c[valid]
    if not len(r):
        raise ValueError("no in-specimen window")
    types = np.sum(
        [summed(labels == k)(r, c, side, side) >= 4 for k in range(3, 8)], axis=0
    )
    oil = labels >= 3
    if host is not None:
        assert labels.shape == host.shape
        gain = summed(oil & (host < 3))(r, c, side, side)
        loss = summed((~oil) & (host >= 3))(r, c, side, side)
        detail = np.minimum(gain, loss)
    else:
        rows = summed(oil[1:] != oil[:-1])(r, c, side - 1, side)
        cols = summed(oil[:, 1:] != oil[:, :-1])(r, c, side, side - 1)
        detail = rows + cols
    center = (2 * r + side - h) ** 2 + (2 * c + side - w) ** 2
    j = np.lexsort((c, r, center, -detail, -types))[0]
    sl = np.s_[r[j] : r[j] + side, c[j] : c[j] + side]
    a = labels[sl]
    assert a.min() > 0 and a.shape == (side, side)
    assert (np.bincount(a.ravel(), minlength=8)[3:] >= 4).sum() == types[j]
    if host is not None:
        b = host[sl]
        assert detail[j] == min(((a >= 3) & (b < 3)).sum(), ((a < 3) & (b >= 3)).sum())
    else:
        assert detail[j] == sum(
            np.count_nonzero(np.diff(a >= 3, axis=t)) for t in (0, 1)
        )
    return sl, dict(
        row=int(r[j]),
        col=int(c[j]),
        side=side,
        types=int(types[j]),
        criterion=int(detail[j]),
    )


def check_record(folder, key, lock):
    name = folder / key
    record = st.read(folder / "result.json")
    if record["lock"] != lock or st.sha(name) != record["files"][key]:
        raise ValueError("unverified " + str(name))
    return record


def samples(folder, lock, scale, host, scan):
    train = {}
    pred = {}
    models = {}
    z = int(scan.key.split("/")[1])
    for arm in MAIN:
        d = folder / arm
        rec = check_record(d, "training.npz", lock)
        assert rec["scale"] == asdict(scale)
        assert rec["job"]["method"] == arm
        models[arm] = dict(model=rec["model"], views=rec["supply"].get("hashes", []))
        with np.load(d / "training.npz", allow_pickle=False) as f:
            for key, b in [("x", scale(host.x)), ("y", host.y)]:
                np.testing.assert_array_equal(f["fitted_" + key + "_0"], b)
                if arm != "d4":
                    train[arm + "_" + key] = f["aux_" + key + "_0"]
            if arm != "d4":
                assert (
                    st.signature([train[arm + "_x"], train[arm + "_y"]])
                    == models[arm]["views"][0]
                )
        check_record(d, "predictions.npz", lock)
        with np.load(d / "predictions.npz", allow_pickle=False) as f:
            y = f[scan.key.replace("/", "_")]
        np.testing.assert_array_equal(y.shape, scan.y.shape)
        assert y.min() >= 0 and y.max() <= 7
        with np.load(d / "counts.npz", allow_pickle=False) as f:
            k = scan.key.split("/")[0]
            j = cohort.scan_test(k).index(z)
            cm = np.bincount((8 * scan.y + y).ravel(), minlength=64).reshape(8, 8)
            np.testing.assert_array_equal(cm, f[k + "_cm"][j])
        pred[arm] = y
    return train, pred, models


def prepare(core, plan, inventory, folder=None):
    e = cohort.episode(core, 0, 4)
    assert e.properties() == {
        **plan["spec"]["training"][e.key],
        "support": tuple(plan["spec"]["training"][e.key]["support"]),
    }
    t = corpus.support(e)
    meas = corpus.paired(core, cohort.scan_test(core)[28])
    for a in [*t, meas]:
        assert inventory[a.key] == a.digest
    scale = learner.estimate(t)
    levels = np.quantile(
        np.concatenate([scale(a.x)[a.y > 0] for a in t]), [0.002, 0.998]
    )
    cfg = plan["recipe"]["supply"]
    canvas_set, lib = canvas.prepare_panels(
        t, e.seed, cfg["power"], cfg["load"], cfg["naux"]
    )
    p = canvas_set[0]
    host = t[0]
    assert np.array_equal(p.base[1], host.y)
    lift, ids, ngrp, q, edit = graft.prepare(
        scale(p.intensity), p.labels, host.y >= 3, 8, "tube"
    )
    _, band = tube(p.labels >= 3, 2)
    train = dict(
        host_x=scale(host.x),
        host_y=host.y,
        plan_x=scale(p.intensity),
        plan_y=p.labels,
        lift=lift,
        condition=q,
        edit=edit,
        band=band,
        owners=p.owners,
    )
    test = dict(image=scale(meas.x), truth=meas.y)
    slices = {"aux": window(p.labels, 256, host.y), "test": window(meas.y, 256)}
    if core == "B":
        slices["flow"] = window(p.labels, 128, host.y)
    info = dict(
        episode=e.properties(),
        scan=core,
        spacing=cohort.SPACING[core],
        window=levels.tolist(),
        host=host.key,
        observed=meas.key,
        models={},
        intensity_scale=asdict(scale),
        boxes={k: v[1] for k, v in slices.items()},
    )
    if folder is not None:
        scenes, readers, models = samples(
            folder / "runs" / e.key / "u", plan["id"], scale, host, meas
        )
        info["models"] = models
        np.testing.assert_array_equal(scenes["fixed_y"], host.y)
        np.testing.assert_array_equal(scenes["layout_y"], p.labels)
        np.testing.assert_array_equal(scenes["layout_x"], scale(p.intensity))
        for arm in MAIN[2:]:
            ab = scenes[arm + "_y"]
            np.testing.assert_array_equal(
                np.where(ab >= 3, ab, 0), np.where(p.labels >= 3, p.labels, 0)
            )
        y = scenes["graft_y"]
        np.testing.assert_array_equal(np.minimum(y[q != 4], 3), q[q != 4])
        np.testing.assert_array_equal(scenes["graft_x"][~edit], scale(host.x)[~edit])
        train.update(scenes)
        test.update(readers)
    output = {}
    for label, (sl, position) in slices.items():
        boxes = {}
        items = test if label == "test" else train
        for k, v in items.items():
            a = np.ascontiguousarray(v[sl])
            boxes[k] = st.signature([a])
            output[label + "_" + k] = a
        info["boxes"][label]["hashes"] = boxes
        if label == "test":
            position["section"] = meas.key
        else:
            position["section"] = host.key
    return info, output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--runs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cores", default="PBW")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--select", action="store_true")
    how.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if not (args.select or args.plan or args.runs is not None):
        p.error("Provide --runs, or choose a selection check.")
    os.environ["ROCK_CT"] = str(args.root.resolve())
    cv2.setNumThreads(1)
    scheme = st.read(BASE / "code" / "lock.json")
    assert st.freeze_code() == scheme["sources"]
    with (BASE / "code" / "pixels.csv").open(encoding="utf8") as stream:
        inventory = {
            r["scan"] + "/" + r["z"]: r["pair_sha256"] for r in csv.DictReader(stream)
        }
    for c in args.cores:
        info, out = prepare(
            c, scheme, inventory, None if args.select or args.plan else args.runs
        )
        info["lock"] = scheme["id"]
        info["stage"] = (
            "selection" if args.select else "layout" if args.plan else "completed"
        )
        folder = args.out / c
        if not args.select:
            info["digest"] = st.array_file(folder / "fields.npz", **out)
        st.json_file(folder / "fields.json", info)
        for label, pos in info["boxes"].items():
            print(
                c,
                label,
                pos["section"],
                *(pos[k] for k in ("row", "col", "side", "types", "criterion")),
            )


if __name__ == "__main__":
    main()
