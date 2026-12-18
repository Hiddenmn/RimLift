"""CPU checks on small artificial arrays. No data download, fitting or CUDA device needed."""

from __future__ import annotations
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import torch
import numpy as np
from scipy import ndimage
import cv2
import diagnosis
import cohort
import inference_stats
import outcomes
import geostat
import interfaces
import learner
import layout
import graft
import bridge
import contact_path
import context
import fibre
import material_bridge
import carry
import canvas
import harmonic


def zones():
    rng = np.random.default_rng(5032)
    for _ in range(40):
        y = rng.integers(0, 8, size=(65, 79), dtype=np.uint8)
        y[3:23, 1:57] = 1
        y[34:48] = 3
        d = np.where(
            y >= 3,
            ndimage.distance_transform_cdt(y >= 3, metric="taxicab"),
            ndimage.distance_transform_cdt(y < 3, metric="taxicab"),
        )
        z = d.clip(1, 3) - 1
        p = rng.integers(0, 8, y.shape, dtype=np.uint8)
        assert np.array_equal(learner.edge_codes(y) + p, z * 64 + y * 8 + p)
    print(
        "Both sides of 1/2-pixel border rings agree with a separate L1 distance transform."
    )


def examples(rng):
    support = []
    for j in range(4):
        x = rng.standard_normal((176, 150)).astype("f4")
        y = rng.integers(1, 3, size=x.shape, dtype="u1")
        y[:4] = 0
        y[6, 3:11] = 4
        y[6:18, 45] = 3
        y[42:45, 32:35] = 5
        y[50:70, 39:45] = 6
        y[90:111, 66:81] = 7
        y[102:104, 71:75] = 1
        y[115:124, :5] = 3  # cut at frame
        y[134:140, 4] = 3
        y[140, 4] = 6  # mixed label
        y[125, 11] = 5  # smaller than threshold
        y[4, 24:31] = 4  # touches exterior
        support.append(SimpleNamespace(x=x, y=y, key=str(j)))
    return support


def lifted():
    rng = np.random.default_rng(24123)
    fields = examples(rng)
    ps, lib = canvas.prepare_panels(fields, 9234, b=0.5, fac=2)
    assert len(lib) == len(fields) * 5 and len(ps) == 8
    crops = learner.Crops(
        [(r.x, r.y) for r in fields] + [(p.intensity, p.labels) for p in ps],
        6,
        96,
        device="cpu",
    )
    for mode in ("half", "fade", "only"):
        t = crops.schedule(91, 900, 4, mode)
        slots = (t[:, 0] >= crops.starts[4]).sum(dim=1).numpy()
        if mode == "fade":
            assert (np.diff(slots) <= 0).all() and (slots[0], slots[-1]) == (6, 0)
        if mode == "half":
            assert (slots == 3).all()
        assert slots.sum() == (0 if mode == "only" else 2700)
    assert set(a.area for a in lib) == {8, 12, 9, 120, 307}
    for keep in [True, False]:
        canvas.prepare_panels(fields, 9234, b=0, fac=1, keep=keep)
    for fade in [False, True]:
        carry.backgrounds(fields, lib, ps, lambda v: v, 8, fade, True)
    for p in ps:
        for method in ["screen", "blur"]:
            h, v = harmonic.fix(p, lambda a: a.copy(), method)
            assert np.array_equal(v, p.labels) and np.array_equal(
                h[v >= 3], p.intensity[v >= 3]
            )
        x, y = p.intensity, p.labels
        oil = y >= 3
        old = p.base[1] >= 3
        far = ~graft.district(oil, old, 8)
        for variant in ["tube", "orth", "pixel", "free"]:
            level, codes, n, q, w = graft.prepare(x, y, old, 8, variant)
            assert (q[oil] == 3).all() and (q[far] == y[far]).all()
            # The unknown CT and labels cannot influence the observed fields.
            u, a = x.copy(), y.copy()
            a[q == 4] = 3 - a[q == 4]
            unknown = w & (~oil if variant != "free" else True)
            u[unknown] = rng.standard_normal(unknown.sum())
            other = graft.prepare(u, a, old, 8, variant)
            assert n == other[2] and np.array_equal(codes, other[1])
            assert np.array_equal(q, other[3]) and np.array_equal(w, other[4])
            np.testing.assert_array_equal(level, other[0])
            assert np.array_equal(level[~w], x[~w])
            if variant != "tube":
                continue
            # Full A=[A_oil; A_far]; the band values and all far data form EAx.
            A = contact_path.Lift(oil[None], "cpu")
            A.fixed |= torch.from_numpy(far[None])
            raw = rng.standard_normal(x.shape).astype("f4")
            fixed = graft.postprocess(raw, x, oil, ~far)
            assert np.array_equal(fixed[far], raw[far])
            shifted = torch.from_numpy((fixed - x)[None])
            assert A.sample(shifted).abs().max().item() < 2e-6
            z = torch.tensor([0.0]).expand(1, *x.shape).clone()
            z[0].copy_(torch.from_numpy(x))
            v = A.impose(z, torch.zeros(A.n))
            v[0][far] = 0
            # Compute the oblique residual directly, incorporating far boundaries.
            noise = x - level
            t = torch.from_numpy(noise[None])
            assert A.sample(t).abs().max().item() < 2e-6 and not torch.any(t[0][far])
            assert A.sample(v).abs().max().item() < 2e-6
            # With a zero background, torch and NumPy extensions must coincide.
            restricted = np.where(far, 0, x)
            target = graft.prepare(restricted, y, old, 8, variant)[0]
            np.testing.assert_allclose(
                A.extend(A.sample(z))[0].numpy(), target, atol=2e-6
            )
            # Independently test the claim about all edges within each enlarged band.
            direction = torch.randn(A.n)
            correction = A.extend(direction)[0].numpy()
            lab = A.region[0].numpy()
            for i in (0, 1):
                l = np.moveaxis(lab, i, 0)
                valid = (l[1:] == l[:-1]) & (l[1:] > 0)
                assert np.all(
                    np.diff(np.moveaxis(correction, i, 0), axis=0)[valid] == 0
                )
            # Shuffling oil intensities within the band changes the pixels but not the observed mean.
            alt = x.copy()
            for g in np.unique(codes[oil]):
                alt[codes == g] = rng.permutation(x[codes == g])
            np.testing.assert_allclose(
                graft.prepare(alt, y, old, 8, variant)[0], level, atol=1e-6
            )
            # D4 equivariance of the lift (arbitrary labels natively, independent of band numbering).
            for g in range(8):
                def f(a, symmetry=g):
                    return np.ascontiguousarray(layout.transform(a, symmetry))

                np.testing.assert_allclose(
                    graft.prepare(f(x), f(y), f(old), 8, variant)[0],
                    f(level),
                    atol=2e-6,
                )
    print(
        "Layout, donor coordinates, levels, non-disclosure of free fields and band-edge invariants OK."
    )


def run():
    torch.manual_seed(200)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for work in [
        cohort.validate,
        inference_stats.validate,
        diagnosis.validate,
        zones,
        outcomes.validate,
        interfaces.validate,
        geostat.validate,
        material_bridge.validate,
        bridge.verify,
        contact_path.tests,
        context.validate,
        fibre.validate,
        lifted,
    ]:
        work()
    print("All CPU checks passed.")


if __name__ == "__main__":
    run()
