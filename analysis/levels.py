"""Single-update illustration and individual mean diagnostics on the saved examples.

This is not a comparison of trained models with different projections.
Given the exact same provisional image from the free generator, apply
two different right inverses *once*. Separately measure the profile
means in the saved RimLift examples. No hypothesis tests use these rows.
"""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np
import cv2
from metrics import read, write_csv, BASE
from verify_tables import check_lock
import bridge
import cohort


def lookup(folder, arm, tag):
    p = folder / arm
    h = read(p / "result.json")
    f = p / "training.npz"
    if (
        h["lock"] != tag
        or h["files"][f.name] != hashlib.sha256(f.read_bytes()).hexdigest()
    ):
        raise ValueError("unverified " + arm)
    with np.load(f, allow_pickle=False) as a:
        images = [(a[f"aux_x_{j}"], a[f"aux_y_{j}"]) for j in [0, 1]]
    return images, h["supply"]["model"]


def measure(runs, tag, c):
    e = cohort.episode(c, 0, 4)
    folder = runs / "runs" / e.key / "u"
    panels, mc = lookup(folder, "layout", tag)
    free, mf = lookup(folder, "graft_free", tag)
    post, mp = lookup(folder, "graft_post", tag)
    full, mg = lookup(folder, "graft", tag)
    assert len({r["placement_id"] for r in (mc, mf, mp, mg)}) == 1
    assert mf["generator"]["weights"] == mp["generator"]["weights"]
    rows = []
    for j, ((x, y), (v, z), (lift, w), (final, g)) in enumerate(
        zip(panels, free, post, full, strict=True)
    ):
        assert np.array_equal(z, w)
        oil = y >= 3
        for layer in (g, z):
            assert np.array_equal(oil, layer >= 3) and np.array_equal(
                y[oil], layer[oil]
            )
        nb, b = bridge.tube(oil, 2)
        nc, ids = cv2.connectedComponents(oil.view("u1"), connectivity=4)
        ar = ids[oil]
        bt = b[oil]
        center = np.zeros(nc, dtype=int)
        center[ar] = bt
        assert np.array_equal(center[ar], bt)
        count = np.bincount(center, minlength=nb)
        areas = np.bincount(ar, minlength=nc)[1:]
        multi = count[center[1:]] > 1
        single = ~multi

        # Floating point errors for grouping and for the induced level shifts.
        def means(q):
            return bridge.offset(q[oil].astype(float) - x[oil], oil, b, nb)[1:]

        def emean(q):
            return (
                np.bincount(ar, weights=q[oil].astype(float) - x[oil], minlength=nc)[1:]
                / areas
            )

        errors = means(v)
        delta = np.r_[0, -errors]
        h = lift.astype(float) - v
        np.testing.assert_allclose(h[b > 0], delta[b[b > 0]], atol=1e-6)
        # An oil-only orthogonal correction of the same provisional field.
        orth = np.zeros_like(v, dtype=np.float64)
        orth[oil] = delta[bt]
        assert np.max(np.abs(means(v + orth))) < 1e-8
        assert np.max(np.abs(means(lift))) < 2e-5
        assert np.max(np.abs(means(final))) < 2e-5
        a = emean(lift)
        np.testing.assert_allclose(a, emean(v) + delta[center[1:]], atol=1e-6)
        f = emean(final)
        assert np.max(abs(f[single])) < 2e-5

        def grad(q, selector):
            s = []
            for ax in (0, 1):
                change = np.diff(q, axis=ax)
                if selector == "contour":
                    ok = np.diff(oil, axis=ax)
                else:
                    positive = b > 0
                    ok = (np.diff(positive, axis=ax) == 0) & (np.diff(b, axis=ax) == 0)
                    ok &= np.take(positive, range(q.shape[ax] - 1), axis=ax)
                s.append(change[ok])
            return np.concatenate(s)

        orth_c = grad(orth, "contour")
        p_c = grad(h, "contour")
        p_b = grad(h, "band")
        assert np.max(abs(p_b)) < 2e-6
        assert np.max(abs(p_c)) < 2e-6
        assert areas.sum() == oil.sum()
        # Orthogonal and band corrections to the same provisional image.
        # The CT area pays for preserving all predicted contact differences.
        widths = np.bincount(b.ravel(), minlength=nb)
        widths[0] = 0
        widths -= np.bincount(bt, minlength=nb)
        assert np.all(widths >= 0)
        count_edge = np.zeros(nb, dtype=np.int64)
        for axis in (0, 1):
            left, right = np.moveaxis(oil, axis, 0)[:-1], np.moveaxis(oil, axis, 0)[1:]
            aidx = np.moveaxis(b, axis, 0)[:-1][left != right]
            assert (aidx > 0).all()
            count_edge += np.bincount(aidx, minlength=nb)
        assert count_edge.sum() == len(orth_c)
        predicted = float(count_edge @ np.square(delta))
        contrast = float(np.square(orth_c).sum())
        np.testing.assert_allclose(contrast, predicted, rtol=1e-7, atol=1e-8)
        charge = float(widths @ np.square(delta))
        h_star = h.copy()
        # Rebuild the exact band amplitude before evaluating the identity in float64.
        h_star[b > 0] = delta[b[b > 0]]
        np.testing.assert_allclose(h_star[oil], orth[oil])
        assert np.max(abs(h_star[~oil] - h[~oil])) < 2e-6
        extra = float(np.square(h_star).sum() - np.square(orth).sum())
        np.testing.assert_allclose(
            extra, np.square(h_star - orth).sum(), rtol=1e-8, atol=1e-9
        )
        assert extra >= charge - 1e-8
        assert count_edge[0] == 0
        rows.append(
            dict(
                source=c,
                panel=j,
                profiles=nc - 1,
                bands=nb - 1,
                grouped=int(multi.sum()),
                grouped_pixels=int(areas[multi].sum()),
                oil=int(areas.sum()),
                single_level_peak=float(abs(f[single]).max()),
                pooled_level_peak=float(abs(means(final)).max()),
                grouped_mean_abs=float(abs(f[multi]).mean()),
                grouped_pooled_abs=float(
                    abs(f[multi]) @ areas[multi] / areas[multi].sum()
                ),
                individual_mean_abs=float(abs(f).mean()),
                post_individual_abs=float(abs(a).mean()),
                free_band_abs=float(abs(errors).mean()),
                post_band_peak=float(abs(means(lift)).max()),
                oil_shift_ss=float(np.square(orth).sum()),
                band_extra_ss=charge,
                total_extra_ss=extra,
                full_lift_ss=float(np.square(h).sum()),
                orth_contrast_ss=contrast,
                faces=len(orth_c),
                orth_contour_abs=float(abs(orth_c).mean()),
                lift_contour_peak=float(abs(p_c).max()),
                lift_band_peak=float(abs(p_b).max()),
                band_edges=len(p_b),
                lift_contour_abs=float(abs(p_c).mean()),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--cores", default=cohort.CORES)
    parser.add_argument("--out", type=Path, default=BASE / "results")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    plan = check_lock()
    rows = [row for c in args.cores for row in measure(args.runs, plan["id"], c)]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "levels.csv", rows)
    print(
        "Single-step checks:",
        sum(r["profiles"] for r in rows),
        "profiles;",
        sum(r["bands"] for r in rows),
        "bands;",
        sum(r["faces"] for r in rows),
        "contact faces.",
    )
