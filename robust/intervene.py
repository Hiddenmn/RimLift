"""Three one-change sensitivity controls with fixed generator weights.

The training representation, full starting noise, lift E b, support and
oil geometries are the same as for the primary RimLift sample.
Only inference changes. The downstream learner and its seed do not.
"""

from __future__ import annotations
import argparse
from copy import copy
from dataclasses import replace
import gc
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import cv2
import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import protocol, runner, supply, layout, graft, contact_path
import storefront as st

ARMS = {
    "dominant": "Use the majority contact phase of this support on all rim sites.",
    "terminal": "Use the band projection P at the last update only.",
    "local_q": "Use orthogonal Q instead of P at every reverse update.",
}


def description():
    coding = BASE / "code"
    plan = protocol.verify(coding / "recipe.json", coding / "lock.json")
    cfg = plan["recipe"]
    recipe = dict(
        use="fixed_denoiser",
        deterministic=True,
        supply=cfg["supply"],
        readers={"u": cfg["readers"]["u"]},
        groups=[dict(tag="inference", n=[4], readers=["u"], arms=sorted(ARMS), stop=8)],
    )
    body = dict(
        parent=plan["id"],
        recipe=recipe,
        changes=ARMS,
        reference="graft",
        mask="Count all four-neighbour oil to rock or water faces in the four labelled sections. Choose rock if tied.",
        sources={"intervene.py": st.source_hash(__file__)},
    )
    return dict(**body, id=st.fingerprint(body))


def change_rim(panel, mode):
    y = panel.labels
    oil = y >= 3
    rim = (cv2.dilate(oil.astype("u1"), layout.CROSS) > 0) & (~oil)
    assert (rim == (panel.known & ~oil)).all()
    assert np.isin(y[rim], [1, 2]).all()
    new = y.copy()
    new[rim] = mode
    return replace(panel, labels=new), int(np.sum(y != new))


def use_q(model):
    # The prepare method remains bound to the original generator. Only
    # decode uses the pre-existing orthogonal operator. This is different
    # from training and sampling in the oil-only representation.
    assert model.variant == "tube"
    projection = copy(model)
    projection.variant = "orth"
    assert projection.net is model.net
    return SimpleNamespace(prepare=model.prepare, decode=projection.decode)


class ProbeBank(supply.Bank):
    def __init__(self, e, options):
        super().__init__(e, options=options)
        cnt = sum(layout.body_faces(t.y) for t in self.support).sum(0)
        assert cnt[1] + cnt[2] > 0
        self.mode = 1 if cnt[1] >= cnt[2] else 2
        self.change = None

    def recompose(self, amount=2.0, beta=0.5):
        panels, meta = super().recompose(amount, beta)
        if self.change != "dominant":
            return panels, meta
        out, changed = zip(*(change_rim(p, self.mode) for p in panels))
        return list(out), dict(meta, mode=self.mode, rim_pixels=list(changed))

    def renderer(self, key, factory):
        model = super().renderer(key, factory)
        return use_q(model) if self.change == "local_q" else model

    def make(self, method):
        assert method in ARMS
        self.change = method
        a = graft.generate(self, ["last"] if method == "terminal" else [])
        a.record["intervention"] = method
        return a


class Check(runner.Runner):
    def group(self, job):
        assert not (job["keep"] or job["case"] or job["keep_gen"])
        assert job["reader"] == "u"
        key = job["episode"].key, job["options"]
        if key != self.current:
            self.batch = self.loaded = self.bank = None
            gc.collect()
            torch.cuda.empty_cache()
            self.bank = ProbeBank(job["episode"], job["options"])
            self.current = key
        # Use the canonical timing, hashes, histograms and evaluation.
        return super().group(job)


def masking_check():
    # Discarding a velocity outside the editable area must occur before
    # projection, since E can otherwise bring a change back to the edit.
    oil = np.zeros((1, 23, 27), bool)
    oil[0, 10:14, 13:17] = True
    area = graft.district(oil[0], oil[0], 8)[None]
    active = torch.as_tensor(area)
    op = contact_path.Lift(oil, "cpu", 2, 12)
    op.fixed |= ~active
    rng = np.random.default_rng(113)
    x = torch.as_tensor(rng.normal(size=area.shape), dtype=torch.float32)
    alt = x + (~active) * 64.0

    def step(pred):
        raw = active * (-np.sin(np.pi / 40) * pred)
        return raw - op.extend(op.sample(raw))

    z = step(x)
    assert torch.equal(z, step(alt)) and z[~active].abs().max().item() == 0
    assert op.sample(z).abs().max().item() < 1.0e-6
    assert not torch.equal(
        step(x),
        step(x + active * torch.as_tensor(rng.normal(size=area.shape), dtype=x.dtype)),
    )
    print("Outside-velocity perturbation discarded; active control changed.")


def unit(sel):
    masking_check()
    for j in sel:
        if j["method"] != "dominant":
            continue
        bank = ProbeBank(j["episode"], j["options"])
        panels, a = bank.recompose()
        bank.change = "dominant"
        other, b = bank.recompose()
        assert a["placement_id"] == b["placement_id"] and len(other) == len(panels) == 8
        for p, q, k in zip(panels, other, b["rim_pixels"], strict=True):
            assert np.array_equal(p.labels >= 3, q.labels >= 3)
            counts = layout.body_faces(q.labels)
            oldcounts = layout.body_faces(p.labels)
            assert (
                counts[:, 3 - bank.mode].sum() == 0
                and oldcounts[:, 3 - bank.mode].sum() >= k
            )
            assert np.array_equal(oldcounts.sum(1), counts.sum(1))

            def obs(t):
                return graft.prepare(
                    bank.scale(t.intensity), t.labels, t.base[1] >= 3, 8, "tube"
                )

            x, u = obs(p), obs(q)
            assert all(np.array_equal(x[v], u[v]) for v in [0, 1, 2, 4])
            assert np.array_equal(x[3] == 4, u[3] == 4)
            assert np.sum(x[3] != u[3]) == k
        assert np.array_equal(
            bank.memo[("relocate", 2.0, 0.5)][0][0].labels, panels[0].labels
        )
        print(
            j["episode"].key,
            bank.mode,
            sum(b["rim_pixels"]),
            "sites with a changed rim label",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--draw", nargs="+", type=int)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    config = description()
    f = BASE / "robust" / "intervene.json"
    if args.record:
        if f.exists():
            raise FileExistsError(f)
        st.json_file(f, config)
        print(config["id"])
        return
    cv2.setNumThreads(1)
    if args.root:
        os.environ["ROCK_CT"] = str(args.root.resolve())
    chosen = [
        j
        for j in runner.jobs(config["recipe"])
        if not args.draw or j["episode"].draw in args.draw
    ]
    if not chosen:
        raise ValueError("no draws")
    print(config["id"], len(chosen))
    if args.check:
        unit(chosen)
        return
    runner.ensure_same(st.read(f), config, "supplemental plan")
    if not args.out:
        ap.error("--out is required")
    log = args.out / "experiment.json"
    if log.exists():
        runner.ensure_same(st.read(log), config, "supplemental experiment")
    elif args.verify:
        raise FileNotFoundError(log)
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("select a separate empty output folder")
    else:
        st.json_file(log, config)
    if args.verify:
        missing = [
            j["name"]
            for j in chosen
            if not runner.complete(args.out / "runs" / j["name"], j, config["id"], True)
        ]
        if missing:
            raise ValueError(missing)
        print("all", len(chosen), "fits and files present")
        return
    run = Check(args.out, config["recipe"], config["id"], True, st.setup(True))
    for j in chosen:
        run.step(j)


if __name__ == "__main__":
    main()
