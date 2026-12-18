"""Data descriptions using original CT units and native reference maps.

The contact description measures label adjacency in 2D, not wettability.
This program describes the stacks independently of any augmentation or
reader output. No descriptive statistics are passed to the learning code.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import os
import csv
import numpy as np
import cv2
from metrics import BASE, LABELS, TYPES, write_csv
import cohort
import corpus
import layout


def pool_median(counts):
    cumulative = counts.cumsum()
    n = int(cumulative[-1])
    if not n:
        return None
    lo = int(cumulative.searchsorted((n + 1) // 2))
    hi = int(cumulative.searchsorted((n + 2) // 2))
    return (lo + hi) * 0.5


def native(rows, bits):
    hist = np.zeros((4, 2**bits), np.int64)
    touches = np.zeros((8, 4), np.int64)
    pixels = np.zeros(8, np.int64)
    section = []
    for r in rows:
        a = corpus.paired(r["scan"], int(r["z"]))
        if a.digest != r["pair_sha256"]:
            raise ValueError(a.key)
        y = a.y
        x = np.rint(a.x * (2**bits - 1)).astype(np.int32)
        categories = 2**bits * np.minimum(3, y).astype(np.int32)
        raw = np.bincount((categories + x).ravel(), minlength=hist.size).reshape(
            hist.shape
        )
        hist += raw
        size = np.bincount(y.ravel(), minlength=8)
        face = layout.body_faces(y)
        touches += face
        pixels += size
        section.append(
            dict(
                scan=r["scan"],
                role=r["role"],
                z=int(r["z"]),
                **dict(zip(LABELS, size, strict=True)),
                **{
                    "faces_" + k: int(face[:, j].sum())
                    for j, k in enumerate(LABELS[:3])
                },
            )
        )
    np.testing.assert_array_equal(hist.sum(1), np.r_[pixels[:3], pixels[3:].sum()])
    return hist, touches, pixels, section


def table(folder):
    with (BASE / "code" / "pixels.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    cv2.setNumThreads(1)
    intensities = {}
    planes = []
    full = []
    bytype = []
    for role in ("support", "evaluation"):
        for name in cohort.SCANS:
            sel = [r for r in rows if r["role"] == role and r["scan"] == name]
            if not sel:
                continue
            zz = sorted(int(r["z"]) for r in sel)
            expected = range(120, 520) if role == "support" else cohort.scan_test(name)
            assert zz == list(expected)
            bits = int(sel[0]["bits"])
            hist, adj, f, s = native(sel, bits)
            intensities[role + '_' + name] = hist
            planes += s
            base = dict(
                role=role,
                scan=name,
                specimen=cohort.SCANS[name],
                n=len(sel),
                first=zz[0],
                last=zz[-1],
                stride=zz[1] - zz[0],
            )
            oil = int(f[3:].sum())
            assert oil > 0
            contact = adj[:, 1:3].sum()
            full.append(
                dict(
                    **base,
                    bits=bits,
                    **dict(zip(LABELS, f, strict=True)),
                    pixels=int(f.sum()),
                    field=int(f[1:].sum()),
                    oil=oil,
                    faces_rock=int(adj[:, 1].sum()),
                    faces_water=int(adj[:, 2].sum()),
                    faces_exterior=int(adj[:, 0].sum()),
                    median_rock=pool_median(hist[1]),
                    median_water=pool_median(hist[2]),
                    median_oil=pool_median(hist[3]),
                    pct_field=100 * oil / f[1:].sum(),
                    pct_fluid=100 * oil / f[2:].sum(),
                    pct_face_rock=100 * adj[:, 1].sum() / contact,
                )
            )
            for j, k in enumerate(TYPES, 3):
                bytype.append(
                    dict(
                        **base,
                        profile=k,
                        pixels=f[j],
                        pct_oil=100 * f[j] / oil,
                        faces_rock=adj[j, 1],
                        faces_water=adj[j, 2],
                        faces_exterior=adj[j, 0],
                    )
                )
            print(name, role, len(sel), "sections", oil, "oil pixels")
    assert len(full) == 10 and len(planes) == len(rows)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "intensities.npz", **intensities)
    write_csv(folder / "section_truth.csv", planes)
    write_csv(folder / "stacks.csv", full)
    write_csv(folder / "reference_types.csv", bytype)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--root", type=Path, required=True)
    q.add_argument("--out", type=Path, default=BASE / "results")
    a = q.parse_args()
    os.environ["ROCK_CT"] = str(a.root.resolve())
    table(a.out)
