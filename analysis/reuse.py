"""Align repeated two-dimensional profiles in the two saved training pairs.

Every translation, rotation and flip is inverted before comparing CT.
The exported CSV contains no CT crops. --fields optionally saves unredacted
working crops for a display; keep that directory with the source images.
"""

from __future__ import annotations

from collections import defaultdict
import argparse
import csv
import os
from pathlib import Path
import cv2
import numpy as np

from metrics import write_csv, BASE, TYPES
from verify_tables import check_lock
from levels import lookup
import canvas
import cohort
import corpus
import learner
import storefront

METHODS = (
    "layout",
    "wide",
    "redraw",
    "graft",
    "graft_free",
    "graft_orth",
    "graft_pixel",
    "graft_post",
)
WINDOW = 64
MAXBOX = 42


def transform(rc, event, shape):
    """Pull an arbitrary set of labelled coordinates through an event."""
    x, y, sym, _ = event
    r, c = rc
    if sym & 1:
        r = shape[0] - 1 - r
    if sym & 2:
        c = shape[1] - 1 - c
    if sym & 4:
        r, c = c, r
    return x + r, y + c


def tile(body):
    h, w = body.mask.shape
    v = np.arange(WINDOW) - WINDOW // 2
    return np.meshgrid(v + h // 2, v + w // 2, indexing="ij")


def inside(v, rc):
    i, j = rc
    return (
        i.min() >= 0
        and j.min() >= 0
        and i.max() < len(v)
        and j.max() < v.shape[1]
        and bool((v[i, j] > 0).all())
    )


def selection(lib, panels, source, events):
    for b in sorted(lib, key=lambda b: (-b.area, b.uid)):
        if b.k == 7 or max(b.mask.shape) > MAXBOX:
            continue
        if sum(i == 0 for i, _, _ in events[b.uid]) < 3:
            continue
        rc = tile(b)
        sr, sc = b.origin
        orig = rc[0] + sr, rc[1] + sc
        if not inside(source[b.name].y, orig):
            continue
        ok = []
        for panel, j, e in events[b.uid]:
            if panel != 0:
                continue
            xy = transform(rc, e, b.mask.shape)
            if inside(panels[0].labels, xy):
                ok.append((j, e, xy))
                if len(ok) == 3:
                    return b, orig, ok
    return None


def patch(ins, host, source, scale, samples, events, panels, lib, core, tag):
    pick = selection(lib, panels, source, events)
    if pick is None:
        print(core, "no profile met the display criteria")
        return
    b, orig, sel = pick
    v = source[b.name]
    arr = {"original": scale(v.x)[orig], "labels": v.y[orig]}
    h, w = b.mask.shape
    k = WINDOW // 2
    ext = np.zeros((WINDOW, WINDOW), dtype=np.uint8)
    loc = np.s_[k - h // 2 : k - h // 2 + h, k - w // 2 : k - w // 2 + w]
    ext[loc] = b.label
    area = ext > 0
    arr["donor"] = ext
    np.testing.assert_array_equal(arr["labels"][area], ext[area])
    info = {
        "tag": tag,
        "source": core,
        "scan": b.name,
        "uid": b.uid,
        "box_shape": [h, w],
        "class": TYPES[b.k - 3],
        "area": int(b.area),
        "spacing": cohort.SPACING[core],
        "host": host,
        "events": [],
        "offset": list(map(int, b.origin)),
        "window": np.quantile(
            np.concatenate([scale(a.x)[a.y > 0] for a in source.values()]),
            [0.002, 0.998],
        ).tolist(),
    }
    for i, (j, e, xy) in enumerate(sel):
        info["events"].append(
            dict(
                index=j,
                placement=list(e),
                top_left=[int(xy[0].min()), int(xy[1].min())],
            )
        )
        for m in ("layout", "wide", "redraw", "graft"):
            x, y = samples[m][0]
            arr[m + "_x_" + str(i)] = x[xy]
            arr[m + "_y_" + str(i)] = y[xy]
            np.testing.assert_array_equal(y[xy][area], ext[area])
            if m in ("layout", "wide"):
                np.testing.assert_array_equal(x[xy][area], arr["original"][area])
    out = ins / core
    out.mkdir(exist_ok=True, parents=True)
    info["digest"] = storefront.array_file(out / "reuse.npz", **arr)
    storefront.json_file(out / "reuse.json", info)
    print(
        core,
        b.name,
        info["class"],
        info["area"],
        "pixels, placements",
        *[j for j, _, _ in sel],
    )


def faces(b):
    """Oil indices and directed boundaries in the coordinates of a library member."""
    i, j = np.where(b.mask)
    assert len(i) == b.area
    rr = i[:, None] + np.array([-1, 1, 0, 0])
    cc = j[:, None] + np.array([0, 0, -1, 1])
    q, w = np.nonzero(b.mask[rr, cc] == 0)
    end = rr[q, w], cc[q, w]
    assert np.all(np.isin(b.label[end], [1, 2]))
    assert len(q) == int(b.contact.sum())
    return (i, j), q, end


def dispersion(values):
    """Return sum over sites of mean squared difference over distinct pairs."""
    a = np.asarray(values, dtype=np.float64)
    m, n = a.shape
    assert m >= 2 and n > 0
    gap = 2 * np.var(a, axis=0, ddof=1)
    if m <= 5 and n <= 1500:
        # Explicitly check the identity (diagnostic only).
        pair = np.triu_indices(m, 1)
        test = np.mean((a[pair[0]] - a[pair[1]]) ** 2, axis=0)
        np.testing.assert_allclose(gap, test, rtol=1e-7, atol=1e-12)
    return float(gap.sum())


def repeated(c, study, folder, display):
    episode = cohort.episode(c, 0, 4)
    cfg = study["recipe"]["supply"]
    support = corpus.support(episode)
    with (BASE / "code" / "pixels.csv").open(encoding="utf8") as stream:
        inventory = {
            r["scan"] + "/" + r["z"]: r["pair_sha256"] for r in csv.DictReader(stream)
        }
    for t in support:
        assert inventory[t.key] == t.digest
    scale = learner.estimate(support)
    root = folder / "runs" / episode.key / "u"
    events = defaultdict(list)
    panels, lib = canvas.prepare_panels(
        support, episode.seed, cfg["power"], cfg["load"], cfg["naux"]
    )
    panels = panels[:2]
    for j, p in enumerate(panels):
        for k, e in enumerate(p.provenance):
            events[e[3]].append((j, k, e))
    saved = {m: lookup(root, m, study["id"]) for m in METHODS}
    samples = {m: y[0] for m, y in saved.items()}
    assert len({x["placement_id"] for _, x in saved.values()}) == 1
    for p, (x, y) in zip(panels, samples["layout"], strict=True):
        np.testing.assert_array_equal(p.labels, y)
        np.testing.assert_array_equal(scale(p.intensity), x)
    if display:
        patch(
            display,
            support[0].key,
            {v.key: v for v in support},
            scale,
            samples,
            events,
            panels,
            lib,
            c,
            study["id"],
        )

    sums = defaultdict(lambda: np.zeros(6, dtype="f8"))
    for key, appear in events.items():
        if len(appear) < 2:
            continue
        assert lib[key].uid == key
        b = lib[key]
        rc, which, end = faces(b)
        indices = []
        for j, k, e in appear:
            xy = transform(rc, e, b.mask.shape)
            pq = transform(end, e, b.mask.shape)
            t = panels[j]
            assert (t.owners[xy] == k + 1).all() and (t.owners[pq] == k + 1).all()
            np.testing.assert_array_equal(t.labels[xy], b.label[rc])
            np.testing.assert_array_equal(t.labels[pq], b.label[end])
            np.testing.assert_array_equal(t.intensity[xy], b.ct[rc])
            np.testing.assert_array_equal(t.intensity[pq], b.ct[end])
            indices.append((j, xy, pq))
        for m, images in samples.items():
            interior = []
            jumps = []
            for j, xy, pq in indices:
                x, y = images[j]
                a = x[xy].astype("f8")
                u = a[which] - x[pq]
                if m in ("layout", "wide", "graft_pixel"):
                    np.testing.assert_array_equal(a, samples["layout"][j][0][xy])
                    np.testing.assert_array_equal(x[pq], samples["layout"][j][0][pq])
                interior.append(a)
                jumps.append(u)
            ds = dispersion(interior)
            de = dispersion(jumps)
            if m in ("layout", "wide", "graft_pixel"):
                assert de == ds == 0
            for goal in ("all", TYPES[b.k - 3]):
                sums[m, goal] += (1, len(appear), b.area, len(which), ds, de)
    data = []
    for (m, typ), z in sums.items():
        data.append(
            dict(
                source=c,
                method=m,
                kind=typ,
                donors=int(z[0]),
                uses=int(z[1]),
                distinct_sites=int(z[2]),
                distinct_faces=int(z[3]),
                ss_sites=z[4],
                ss_faces=z[5],
                rms_sites=np.sqrt(z[4] / z[2]),
                rms_faces=np.sqrt(z[5] / z[3]),
            )
        )
    assert len({r["distinct_faces"] for r in data if r["kind"] == "all"}) == 1
    print(
        c,
        int(sums["layout", "all"][0]),
        "repeated sources, RMS face difference:",
        [(a["method"], round(a["rms_faces"], 4)) for a in data if a["kind"] == "all"],
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=BASE / "results")
    parser.add_argument("--cores", default="PBW")
    parser.add_argument("--fields", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    os.environ["ROCK_CT"] = str(args.root.resolve())
    plan = check_lock()
    if args.cores != "PBW" and args.out.resolve() == BASE / "results":
        raise ValueError("incomplete cores")
    rows = [r for c in args.cores for r in repeated(c, plan, args.runs, args.fields)]
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "reuse.csv", rows)
