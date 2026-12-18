"""Generate additional pairs without segmenting a test image.

Three input routes: a deterministic exercise with geometric shapes,
one of the recorded four-section training sets, or your own indexed
section stack. Use CUDA and --fit for a new rock. The optional CPU
path uses float32 and a different random number generator; it is for
trying out the operator and is not the evaluation implementation.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from torch.nn import functional as F

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import cohort
import contact_path
import corpus
import graft
import layout
import learner
import network
import supply
import storefront as st

MODEL = "generator_graft_rim_tube_8_12_0.pt"


def toy():
    """A fabricated input for a smoke test only; no measured pixels."""
    rng = np.random.default_rng(908)
    y, x = np.mgrid[:154, :163]
    labels = np.ones(y.shape, dtype=np.uint8)
    for i, j, k in [(52, 35, 3), (30, 89, 4), (109, 39, 5), (80, 125, 6), (108, 84, 7)]:
        m, n = y - i, x - j
        labels[m * m + n * n < 20**2] = 2
        region = {
            3: (m * m + n * n < 18**2) & (m * m + n * n > 15**2) & (n < 0),
            4: (m > 0) & (n < 0) & (m - n <= 15),
            5: (m * m + n * n <= 6**2),
            6: (abs(m) <= 13) & (abs(n) <= 3),
            7: ((m - 5) ** 2 + (n + 5) ** 2 < 9**2)
            | ((m + 4) ** 2 + (n - 4) ** 2 < 10**2),
        }[k]
        labels[region] = k
    vals = np.array([0.0, 0.68, 0.42, 0.23], dtype="f4")
    ideal = vals[np.minimum(labels, 3)]
    images = cv2.GaussianBlur(ideal, (5, 5), 1) + rng.normal(0, 0.023, ideal.shape)
    return images[None].astype("f4"), labels[None]


def custom(x, y):
    if y.dtype.kind not in "iu" or x.ndim != 3 or x.shape != y.shape:
        raise ValueError("ct, mask must have shape N,H,W with integer class IDs")
    n, h, w = x.shape
    if not (1 <= n <= 64 and min(h, w) >= 96 and x.size < 2**31):
        raise ValueError(
            "use 1–64 images, each side at least 96 pixels, fewer than 2^31 entries"
        )
    if np.min(y) < 0 or np.max(y) > 7:
        raise ValueError("use class IDs 0–7")
    if x.dtype.kind == "u" and x.dtype.itemsize in (1, 2):
        x = x.astype("f4") / np.float32(np.iinfo(x.dtype).max)
    if x.dtype.kind != "f" or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("ct must be uint8, uint16 or finite float in [0,1]")
    if not ((y == 1).any() and (y == 2).any() and np.any(y >= 3, axis=(1, 2)).all()):
        raise ValueError(
            "need both background materials and at least one oil pixel on each section"
        )
    a = np.ascontiguousarray(x, dtype="f4")
    b = np.ascontiguousarray(y, dtype="u1")
    batch = [
        corpus.Pair("local/" + str(i), z, t, st.signature((z, t)))
        for i, (z, t) in enumerate(zip(a, b, strict=True))
    ]
    if not layout.bodies(batch, minimum=2):
        raise ValueError("no intact single-type 2D profile with a valid rim")
    return batch


class Portable(graft.Graft):
    """Float32 mirror of Graft.decode without CUDA and mixed precision."""

    def __init__(self):
        self.net = network.RenderNet(12, 2).to(memory_format=torch.channels_last)
        self.eye = torch.eye(5)
        self.mask = "rim"
        self.variant = "tube"
        self.width = 8
        self.sweeps = 12
        self.reverse = 20

    @torch.inference_mode()
    def decode(self, q, oil, u, editable, enforce="each"):
        if enforce != "each":
            raise ValueError(enforce)
        h, w = q.shape[-2:]
        fixed = contact_path.Lift(oil, "cpu", 2, self.sweeps)
        fixed.fixed |= torch.from_numpy(~editable)
        ortho = contact_path.Lift(oil, "cpu", 2, kind="orth")
        base = torch.from_numpy(u)
        condition, mask = self.unpack(
            torch.from_numpy(q).long()[:, None],
            base[:, None],
            torch.from_numpy(editable)[:, None],
        )
        z = torch.randn_like(mask) * mask
        z[:, 0] -= ortho.extend(ortho.sample(z[:, 0]))
        pad = (0, (-w) % 8, 0, (-h) % 8)
        if any(pad):
            condition = F.pad(condition, pad, mode="reflect")
        da = math.pi / (2 * self.reverse)
        for k in range(self.reverse, 0, -1):
            cs = torch.full_like(condition[:, :1], math.cos(k * da))
            sn = torch.full_like(cs, math.sin(k * da))
            noisy = F.pad(z, pad, mode="reflect") if any(pad) else z
            v = self.net(torch.cat([noisy, condition, cs, sn], dim=1))[:, :, :h, :w]
            z = mask * (math.cos(da) * z - math.sin(da) * v)
            z[:, 0] -= fixed.extend(fixed.sample(z[:, 0]))
            assert torch.max(fixed.sample(z[:, 0]).abs()) < 2.0e-5
        z[:, 0] += base
        return z.numpy()


class Application(supply.Bank):
    def __init__(self, support, seed, args):
        self.seed = seed
        self.support = support
        self.scale = learner.estimate(support)
        self.real = [(self.scale(t.x), t.y) for t in support]
        self.n = args.count
        self.options = st.read(BASE / "code" / "recipe.json")["supply"]
        self.memo = {}
        self.generators = {}
        self.renderers = {}
        self.save = args.out if args.fit else None
        self.args = args

    def renderer(self, key, factory):
        args = self.args
        if args.fit:
            return super().renderer(key, factory)
        net = factory() if args.device == "cuda" else Portable()
        v = torch.load(args.weights, map_location="cpu", weights_only=True)
        net.net.load_state_dict(v, strict=True)
        net.net.eval()
        self.generators[key] = {
            "weights": st.network_hash(net.net),
            "sha256": st.sha(args.weights),
        }
        return net


def run(args):
    if args.device == "cpu":
        cv2.setNumThreads(1)
        torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    else:
        st.setup(True)
    if args.out.exists():
        raise FileExistsError("choose a new output directory")
    if args.study:
        os.environ["ROCK_CT"] = str(args.root.resolve())
        e = cohort.episode(args.study, 0, 4)
        data = corpus.support(e)
        seed = e.seed
        desc = e.key
        core = e.core
    elif args.demo:
        data = custom(*toy())
        seed = args.seed
        desc = "synthetic exercise: no measured inputs; not a paper result"
        core = "B"
    else:
        with np.load(args.support, allow_pickle=False) as src:
            data = custom(src["ct"], src["mask"])
        seed = args.seed
        desc = "new support"
        core = None
    if not args.fit and not args.weights:
        args.weights = BASE / "weights" / (core + "004_000") / MODEL
    if not args.fit and not args.weights.is_file():
        raise FileNotFoundError(
            "supply --weights or unpack the generator archive: " + str(args.weights)
        )
    model = Application(data, seed, args)
    batch = graft.generate(model, ())
    summary = supply.summary(batch)
    info = batch.record
    if len(batch.pairs) != args.count:
        raise ValueError("incomplete augmentation")
    a, b = zip(*batch.pairs)
    if args.study and args.count == 8:
        record = BASE / "results" / "views.json"
        if record.is_file():
            expected = st.read(record)[core]["fields"]["models"]["graft"]["views"]
            if args.device == "cuda":
                print(
                    "Matches reference tensor fingerprints:",
                    summary["hashes"] == expected,
                )
    args.out.mkdir(parents=True, exist_ok=True)
    digest = st.array_file(args.out / "pairs.npz", ct=np.stack(a), mask=np.stack(b))
    st.json_file(
        args.out / "pairs.json",
        dict(
            source=desc,
            mode=args.device,
            seed=seed,
            generated=summary,
            scale=asdict(model.scale),
            input_digests=[r.digest for r in data],
            model=info,
            sha256=digest,
        ),
    )
    peak = max(x["peak"] for x in info["tube_info"])
    print(desc)
    print(
        len(batch.pairs),
        "pairs;",
        len(model.library),
        "eligible profiles;",
        sum(info["counts"]),
        "placements; max absolute mean error",
        format(peak, ".3g"),
    )
    print("CT uses the support scale. The mask contains indices 0–7.")
    if getattr(args, "preview", False):
        import pair_sheet

        panels, meta = model.recompose(info["load"], info["power"])
        if meta["placement_id"] != info["placement_id"]:
            raise RuntimeError("preview does not match the sampled layouts")
        pair_sheet.write(
            args.out / "preview.pdf", panels, batch.pairs, model.scale, desc
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    route = p.add_mutually_exclusive_group(required=True)
    route.add_argument("--demo", action="store_true")
    route.add_argument("--study", choices=list(cohort.CORES))
    route.add_argument(
        "--support", type=Path, help="NPZ file containing ct and mask arrays"
    )
    how = p.add_mutually_exclusive_group()
    how.add_argument("--fit", action="store_true")
    how.add_argument("--weights", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--count", type=int, default=8)
    p.add_argument(
        "--preview",
        action="store_true",
        help="compare the host, copy and redraw for up to four pairs in preview.pdf",
    )
    p.add_argument("--seed", type=int, default=321)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.study and not args.root:
        p.error("--study requires --root")
    if args.support and not (args.fit or args.weights):
        p.error("use --fit on CUDA or supply your fitted --weights")
    if args.fit and (args.demo or args.device != "cuda"):
        p.error("--fit requires CUDA and a real support")
    if args.seed < 0 or not 1 <= args.count <= 256:
        p.error("use a nonnegative seed and a count from 1 to 256")
    run(args)
