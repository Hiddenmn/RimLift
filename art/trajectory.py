"""Extract the actual sampling path for the method diagram; no training.

A pre-hook records the states seen by the frozen denoiser. All input
fields and both generated pairs must reproduce the original training
digest before any crop can be drawn. The model is loaded weights-only.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import math
import os
import numpy as np
import torch
from fields import (
    BASE,
    window,
    canvas,
    cohort,
    corpus,
    learner,
    graft,
    st,
    check_record,
)
from bridge import tube


def replay(root, runs, folder, core="B"):
    os.environ["ROCK_CT"] = str(root.resolve())
    lock = st.read(BASE / "code" / "lock.json")
    if st.freeze_code() != lock["sources"]:
        raise ValueError("model source has changed")
    st.setup(True)
    e = cohort.episode(core, 0, 4)
    study = runs / "runs" / e.key / "u" / "graft"
    rec = check_record(study, "training.npz", lock["id"])
    g = rec["supply"]["model"]["generator"]
    weight = runs / "generators" / e.key / "generator_graft_rim_tube_8_12_0.pt"
    if st.sha(weight) != g["sha256"]:
        raise ValueError("generator checkpoint")
    base = corpus.support(e)
    assert rec["training"] == corpus.inventory(base)
    scale = learner.estimate(base)
    cfg = lock["recipe"]["supply"]
    panels, lib = canvas.prepare_panels(
        base, e.seed, cfg["power"], cfg["load"], cfg["naux"]
    )
    assert (
        st.fingerprint([p.provenance for p in panels])
        == rec["supply"]["model"]["placement_id"]
    )
    panels = panels[:2]
    sampler = graft.Graft(
        [(scale(a.x), a.y) for a in base],
        e.seed,
        steps=cfg["joint_steps"],
        reverse=cfg["joint_reverse"],
    )
    sampler.net.load_state_dict(
        torch.load(weight, map_location="cpu", weights_only=True)
    )
    sampler.net.eval()
    if st.network_hash(sampler.net) != g["weights"]:
        raise ValueError("wrong model")
    masks = [p.labels for p in panels]
    oil = np.stack(masks) >= 3
    old = [p.base[1] >= 3 for p in panels]
    inputs = [
        sampler.prepare(scale(p.intensity), p.labels, o) for p, o in zip(panels, old)
    ]
    lev = np.stack([a[0] for a in inputs])
    q = np.stack([a[3] for a in inputs])
    edit = np.stack([a[4] for a in inputs])
    host = base[0]
    sl, where = window(masks[0], 128, host.y)
    h, w = masks[0].shape
    t = cfg["joint_reverse"]
    path = []
    # Show the call immediately after update 15, on the same pixels at
    # every scale. Capture the actual full-section forward pass: a separate
    # crop pass would change both the padding and group normalization.
    at = 15
    assert t == 20
    blocks = (*sampler.net.down, sampler.net.mid, *sampler.net.up)
    features = {}

    def capture(index, stride, channels):
        def save(module, args, output):
            if len(path) != at + 1:
                return
            assert output.shape[1] == channels
            assert all(n % stride == 0 for s in sl for n in (s.start, s.stop))
            sy, sx = (slice(s.start // stride, s.stop // stride) for s in sl)
            value = output[0, :, sy, sx].detach().float().cpu().numpy()
            assert np.isfinite(value).all()
            if channels == 2:
                features["velocity"] = value
            else:
                features[f"rms_{index}"] = np.sqrt(np.mean(value ** 2, axis=0))
        return save

    def record(net, args):
        idx = len(path)
        z = args[0][0, :, :h, :w].detach()
        assert z.shape == (12, h, w)
        path.append(z[:2].cpu().numpy())
        angle = math.pi / (2 * t) * (t - idx)
        np.testing.assert_allclose(
            z[-2:, 0, 0].cpu().numpy(), [math.cos(angle), math.sin(angle)], atol=2e-6
        )

    hook = sampler.net.register_forward_pre_hook(record)
    strides = (1, 2, 4, 4, 2, 1)
    widths = (24, 48, 72, 72, 48, 24)
    hooks = [
        block.register_forward_hook(capture(j, stride, channels))
        for j, (block, stride, channels) in enumerate(
            zip(blocks, strides, widths, strict=True)
        )
    ]
    hooks.append(sampler.net.head.register_forward_hook(capture(6, 1, 2)))
    torch.manual_seed(88121 + e.seed)
    try:
        result = sampler.decode(q, oil, lev, edit)
    finally:
        hook.remove()
        for current in hooks:
            current.remove()
    assert len(path) == t and len(features) == 7
    # The water update has no CT projection. Check that the illustrated
    # velocity maps the labelled input step to its immediate successor.
    delta = math.pi / (2 * t)
    water = (math.cos(delta) * path[at][1][sl]
             - math.sin(delta) * features["velocity"][1])
    np.testing.assert_allclose(
        np.where(q[0][sl] == 4, water, 0), path[at + 1][1][sl], atol=2e-6
    )
    for i, (x, d) in enumerate(result):
        y = masks[i].copy()
        y[q[i] == 4] = 1 + (d[q[i] == 4] > 0).astype("u1")
        assert st.signature([x, y]) == rec["supply"]["hashes"][i]
    path.append(np.stack([result[0, 0] - lev[0], result[0, 1]]))
    nb, group = tube(oil[0], 2)
    ids = group[oil[0]]
    sizes = np.bincount(ids, minlength=nb)[1:]
    assert sizes.min() > 0
    levels = []
    for m, z in enumerate(path):
        av = np.bincount(ids, weights=z[0][oil[0]], minlength=nb)[1:] / sizes
        levels.append(
            dict(
                completed=m,
                max_abs_mean=np.max(abs(av)),
                mean_abs_mean=np.mean(abs(av)),
            )
        )
        assert levels[-1]["max_abs_mean"] < 2e-5
        assert np.all(z[0][~edit[0]] == 0) and np.all(z[1][q[0] != 4] == 0)
    with np.load(study / "training.npz", allow_pickle=False) as archive:
        x = archive["aux_x_0"]
        y = archive["aux_y_0"]
    np.testing.assert_array_equal(x, result[0, 0])
    frame = dict(
        host_x=scale(host.x)[sl],
        host_y=host.y[sl],
        graft_x=x[sl],
        graft_y=y[sl],
        lift=lev[0][sl],
        condition=q[0][sl],
        plan_y=masks[0][sl],
        edit=edit[0][sl],
        band=group[sl],
        states=np.stack(path)[:, :, sl[0], sl[1]],
    )
    bounds = np.quantile(
        np.concatenate([scale(a.x)[a.y > 0] for a in base]), [0.002, 0.998]
    )
    info = dict(
        core=core,
        section=host.key,
        location=where,
        window=bounds,
        levels=levels,
        model=g["weights"],
        views=rec["supply"]["hashes"][:2],
        spacing=cohort.SPACING[core],
        lock=lock["id"],
        arrays={k: st.signature([v]) for k, v in frame.items()},
    )
    info["digest"] = st.array_file(folder / "flow.npz", **frame)
    st.json_file(folder / "flow.json", info)
    # Keep the figure-only activations separate from the experimental
    # trajectory archived in results/views.json.
    blocks_info = dict(
        trajectory=info["digest"],
        model=info["model"],
        feature_input_step=at,
        block_channels=widths,
        block_strides=strides,
        arrays={k: st.signature([v]) for k, v in features.items()},
        digest=st.array_file(folder / "blocks.npz", **features),
    )
    st.json_file(folder / "blocks.json", blocks_info)
    print(
        "Both training pairs match. Recorded",
        len(levels),
        "states on",
        nb - 1,
        "bands; peak error",
        max(r["max_abs_mean"] for r in levels),
        ";",
        core,
        e.support,
        where,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core", choices=list(cohort.CORES), default="B")
    args = parser.parse_args()
    replay(args.root, args.runs, args.out, args.core)
