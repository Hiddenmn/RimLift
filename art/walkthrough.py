"""A local, offline viewer for the first field in Fig. 1.

The resulting HTML contains portions of measured data. Keep it with the
data, separate from the source distribution. Requires the gallery.
"""

from __future__ import annotations
import argparse
import base64
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np
from design import arrays, TONE, UNRES
from fields import BASE, st, cohort, corpus, learner, canvas, check_record
import layout


def encode(x, dtype="u1"):
    ar = np.ascontiguousarray(x, dtype=dtype)
    np.testing.assert_array_equal(x, ar)
    return base64.b64encode(ar).decode("ascii")


def thumbnail(y):
    """8 x 8 block coverage: exterior, oil area. The last block may be partial."""
    h, w = y.shape

    def frac(z):
        b = np.pad(z, ((0, -h % 8), (0, -w % 8)))
        return b.reshape(b.shape[0] // 8, 8, -1, 8).sum((1, 3))

    n = frac(np.ones_like(y))
    p = np.stack([frac(y == 0), frac(y >= 3)], axis=2)
    return dict(
        h=n.shape[0],
        w=n.shape[1],
        oil=int((y >= 3).sum()),
        field=encode(np.rint(p * 255.0 / n[:, :, None])),
    )


def placements(p, library, crop):
    """Track each visible oil pixel to its original labelled profile."""
    ids = p.owners[crop]
    mask = p.labels[crop]
    rows = []
    local = np.zeros_like(ids)
    for i, k in enumerate(np.unique(ids[mask >= 3]), 1):
        a, b, g, j = p.provenance[k - 1]
        item = library[j]
        orig = item.label
        moved = layout.transform(orig, g)
        f = (ids == k) & (mask >= 3)
        xx, yy = np.nonzero(f)
        j0 = int(np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2))
        local[f] = i
        assert np.all(mask[f] == item.k)
        assert item.area == int((moved >= 3).sum())
        h, w = moved.shape
        dest = np.s_[a : a + h, b : b + w]
        assert np.all(p.labels[dest][moved > 0] == moved[moved > 0])
        assert np.all(p.owners[dest][moved > 0] == k)
        rows.append(
            dict(
                src=item.name,
                origin=item.origin,
                target=(a, b),
                label=item.k,
                size=item.area,
                visible=len(xx),
                donor=item.uid,
                where=(int(yy[j0]), int(xx[j0])),
                orig=encode(orig),
                moved=encode(moved),
                h=h,
                w=w,
                h0=orig.shape[0],
                w0=orig.shape[1],
            )
        )
    np.testing.assert_array_equal(local > 0, mask >= 3)
    return rows, encode(local)


def data(root, runs, fields):
    os.environ["ROCK_CT"] = str(root.resolve())
    lock = st.read(BASE / "code" / "lock.json")
    assert lock["sources"] == st.freeze_code()
    flow, meta = arrays(fields, "flow")
    assert meta["lock"] == lock["id"] and meta["core"] == "B"
    for key, arr in flow.items():
        assert st.signature([arr]) == meta["arrays"][key]
    sl = meta["location"]
    x0, y0, d = sl["col"], sl["row"], sl["side"]
    crop = np.s_[y0 : y0 + d, x0 : x0 + d]
    ep = cohort.episode("B", 0, 4)
    t = corpus.support(ep)
    scale = learner.estimate(t)
    assert t[0].key == meta["section"]
    cfg = lock["recipe"]["supply"]
    panels, lib = canvas.prepare_panels(
        t, ep.seed, cfg["power"], cfg["load"], cfg["naux"]
    )
    uid = st.fingerprint([a.provenance for a in panels])
    model = {}
    for code in ["layout", "graft"]:
        folder = runs / "runs" / ep.key / "u" / code
        record = check_record(folder, "training.npz", meta["lock"])
        assert record["scale"] == asdict(scale) and record[
            "training"
        ] == corpus.inventory(t)
        model[code] = record["supply"]
        assert uid == model[code]["model"]["placement_id"]
        assert len(model[code]["hashes"]) == 8
        with np.load(folder / "training.npz", allow_pickle=False) as f:
            ct, y = f["aux_x_0"], f["aux_y_0"]
        assert st.signature([ct, y]) == model[code]["hashes"][0]
        if code == "graft":
            np.testing.assert_array_equal(ct[crop], flow["graft_x"])
            np.testing.assert_array_equal(y[crop], flow["graft_y"])
    assert model["graft"]["oil_geometry"] == model["layout"]["oil_geometry"]
    assert meta["views"] == model["graft"]["hashes"][:2]
    assert meta["model"] == model["graft"]["model"]["generator"]["weights"]
    for p, digest in zip(panels, model["layout"]["hashes"], strict=True):
        assert st.signature([scale(p.intensity), p.labels]) == digest
    p = panels[0]
    np.testing.assert_array_equal(flow["host_x"], scale(t[0].x)[crop])
    np.testing.assert_array_equal(flow["host_y"], t[0].y[crop])
    np.testing.assert_array_equal(flow["plan_y"], p.labels[crop])
    q = flow["condition"]
    ct = flow["states"][:, 0] + flow["lift"]
    signs = np.where(q == 4, 1 + (flow["states"][:, 1] > 0).astype("u1"), q)
    assert signs.shape == ct.shape == (21, d, d) and np.isfinite(ct).all()
    np.testing.assert_allclose(ct[-1], flow["graft_x"], atol=3e-7)
    np.testing.assert_array_equal(signs[-1], np.minimum(3, flow["graft_y"]))
    assert np.array_equal(flow["plan_y"] >= 3, q == 3)
    same = q != 4
    np.testing.assert_array_equal(flow["graft_y"][same], flow["plan_y"][same])
    # Use exactly the CT that entered reader training at step 20.
    ct[-1] = flow["graft_x"]
    signs[-1] = flow["graft_y"]
    placements_in_view, owner = placements(p, lib, crop)
    return dict(
        measured=[dict(section=a.key, **thumbnail(a.y)) for a in t],
        layouts=[
            dict(
                host=t[i % len(t)].key,
                n=len(a.provenance),
                unique=len({e[-1] for e in a.provenance}),
                **thumbnail(a.labels),
            )
            for i, a in enumerate(panels)
        ],
        imageSize=list(t[0].y.shape),
        count=len(lib),
        spacing=meta["spacing"],
        y=y0,
        x=x0,
        d=d,
        rows=placements_in_view,
        owner=owner,
        host=encode(flow["host_x"], "<f4"),
        label=encode(flow["host_y"]),
        anchor=encode(flow["lift"], "<f4"),
        condition=encode(q),
        copy=encode(scale(p.intensity)[crop], "<f4"),
        copy_y=encode(p.labels[crop]),
        frames=encode(ct, "<f4"),
        materials=encode(signs),
        bounds=meta["window"],
        palette=TONE,
        oil=UNRES,
        model=meta["model"],
        view=meta["views"][0],
        uid=uid,
        lock=meta["lock"],
        mean=[v["max_abs_mean"] for v in meta["levels"]],
    )


def write(info, out):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    token = "__EXPERIMENT__"
    assert template.count(token) == 1
    encoded = json.dumps(info, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    out.write_text(template.replace(token, encoded), encoding="utf8", newline="\n")
    print("Local walkthrough:", out.name, out.stat().st_size, "bytes")
    print(
        info["count"], "profiles;", len(info["rows"]), "placements intersect the crop."
    )
    print("CT and label arrays are included. Keep this viewer with the source data.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--fields", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    write(data(a.root, a.runs, a.fields), a.out)
