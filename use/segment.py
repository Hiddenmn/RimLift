"""Use a fixed first-draw U-Net on CT, with its original support scale.

Accept one single-channel TIFF, a numeric NPY image or stack, or a
RimLift pairs.npz file (requires --scaled). Output is an indexed NPY
stack, not an RGB picture. No target mask is read.
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from weights import BASE, READER, check_net, learner, st, cohort


def read(path: Path, scaled: bool):
    if path.suffix.lower() == ".npy":
        x = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as f:
            x = f["ct"]
    else:
        with Image.open(path) as f:
            if f.n_frames != 1 or len(f.getbands()) != 1:
                raise ValueError("expected a single grayscale image")
            x = np.array(f)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or min(x.shape[1:]) < 96 or not len(x):
        raise ValueError("expected N,H,W or H,W with both sides >=96")
    if scaled:
        if x.dtype.kind != "f":
            raise ValueError("scaled input must be floating point")
    elif x.dtype.kind == "u" and x.dtype.itemsize in (1, 2):
        x = x.astype("f4") / np.float32(np.iinfo(x.dtype).max)
    elif x.dtype.kind != "f" or x.min() < 0 or x.max() > 1:
        raise ValueError("CT must use uint8, uint16 or floating [0,1] before scaling")
    x = np.ascontiguousarray(x, dtype="f4")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite input")
    return x


def portable(net, x):
    h, w = x.shape[-2:]
    x = F.avg_pool2d(F.pad(x, (0, w % 2, 0, h % 2), mode="reflect"), 2, 2)
    ny, nx = x.shape[-2:]
    z = net(F.pad(x, (0, (-nx) % 32, 0, (-ny) % 32), mode="reflect"))[:, :, :ny, :nx]
    y = F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)
    return y[:, :, :h, :w].argmax(1).byte()


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.out.suffix.lower() != ".npy":
        raise ValueError("choose a new .npy output file")
    episode = cohort.episode(args.source, 0, 4)
    rec = st.read(args.weights / "index.json")[episode.key]
    assert rec["lock"] == st.read(BASE / "code" / "lock.json")["id"]
    assert st.dump(rec["episode"]) == st.dump(episode.properties())
    net = check_net(args.weights / episode.key / READER, rec[READER], READER)
    if args.device == "cpu":
        torch.set_num_threads(max(1, min(os.cpu_count() or 1, 6)))
        predict = portable
    else:
        st.setup(True)
        predict = learner.predict
    net.to(args.device, memory_format=torch.channels_last)
    field = read(args.ct, args.scaled)
    if not args.scaled:
        field = learner.Scale(**rec["scale"])(field)
    output = []
    for start in range(0, len(field), 2):
        x = torch.as_tensor(field[start : start + 2, None], device=args.device)
        output.append(predict(net, x).cpu().numpy())
    y = np.concatenate(output)
    assert y.shape == field.shape and y.dtype == np.uint8 and y.max() <= 7
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as f:
        np.save(f, y, allow_pickle=False)
    print(
        "Input",
        args.ct.name,
        "reader",
        episode.key,
        "shape",
        y.shape,
        "eight class counts",
        np.bincount(y.ravel(), minlength=8).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument("--source", choices=list(cohort.CORES), required=True)
    p.add_argument("--weights", type=Path, default=BASE / "weights")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--scaled",
        action="store_true",
        help="CT already has this reader's support scale",
    )
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
