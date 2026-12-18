"""Sampler length at fixed weights, initial noise, conditions and oil layout.

The original 20-step bank is re-rendered on every support to check its
image hashes. It is never used for a new segmentation fit. Even at one
step the model is the velocity predictor trained on noisy examples.
"""

from __future__ import annotations
import argparse
from copy import copy
import gc
import os
from pathlib import Path
import sys
import cv2
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import protocol, runner, supply, graft
import storefront as st

COUNTS = {f"ddim{k:02d}": k for k in (1, 5, 10, 40)}


def description():
    src = BASE / "code"
    parent = protocol.verify(src / "recipe.json", src / "lock.json")
    cfg = parent["recipe"]
    assert cfg["supply"]["joint_reverse"] == 20
    recipe = dict(
        use="fixed_network_sampling",
        deterministic=True,
        supply=cfg["supply"],
        readers={"u": cfg["readers"]["u"]},
        groups=[
            dict(tag="duration", n=[4], readers=["u"], arms=sorted(COUNTS), stop=8)
        ],
    )
    body = dict(
        parent=parent["id"],
        recipe=recipe,
        reverse=COUNTS,
        reference="graft",
        sources={"chain.py": st.source_hash(__file__)},
    )
    return dict(**body, id=st.fingerprint(body))


class Bank(supply.Bank):
    def renderer(self, key, factory):
        model = super().renderer(key, factory)
        assert model.reverse == 20 and not model.mean and model.variant == "tube"
        view = copy(model)
        view.reverse = self.calls
        assert view.net is model.net

        def predict(z, condition, cosine, sine):
            if self.index % self.calls == 0:
                # Digest the actual inputs to the first denoiser call of
                # each two-image batch, including the native padding.
                self.starts.append(
                    st.signature(
                        tuple(
                            v.detach().cpu().contiguous().numpy()
                            for v in (z, condition, cosine, sine)
                        )
                    )
                )
            self.index += 1
            return model.predict(z, condition, cosine, sine)

        view.predict = predict
        return view

    def sample(self, count):
        self.calls, self.index, self.starts = count, 0, []
        x = graft.generate(self, [])
        assert len(x.pairs) == 8 and self.index == 4 * count
        assert len(set(self.starts)) == 4 and len(self.renderers) == 1
        return x, st.fingerprint(self.starts)

    def make(self, method):
        if not hasattr(self, "replay"):
            ref, self.initial = self.sample(20)
            self.replay = st.fingerprint(supply.summary(ref)["hashes"])
            del ref
        count = COUNTS[method]
        x, initial = self.sample(count)
        assert initial == self.initial
        x.record.update(
            intervention=method, calls=count, inputs_sha=initial, replay_sha=self.replay
        )
        return x


class Sweep(runner.Runner):
    def group(self, job):
        assert not (job["keep"] or job["case"] or job["keep_gen"])
        key = job["episode"].key, job["options"]
        if key != self.current:
            self.batch = self.loaded = self.bank = None
            gc.collect()
            torch.cuda.empty_cache()
            self.bank = Bank(job["episode"], options=job["options"])
            self.current = key
        return super().group(job)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--draw", nargs="+", type=int)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    if args.root:
        os.environ["ROCK_CT"] = str(args.root.resolve())
    config = description()
    f = BASE / "robust" / "chain.json"
    if args.record:
        if f.exists():
            raise FileExistsError(f)
        st.json_file(f, config)
        print(config["id"])
        return
    runner.ensure_same(st.read(f), config, "length plan")
    tasks = list(runner.jobs(config["recipe"]))
    assert len(set(j["name"] for j in tasks)) == len(tasks) == 96
    assert all(j["config"].steps == 900 and j["reader"] == "u" for j in tasks)
    tasks = [j for j in tasks if not args.draw or j["episode"].draw in args.draw]
    if not tasks:
        raise ValueError("no draws")
    print(config["id"], len(tasks))
    if args.check:
        return
    if not args.out:
        ap.error("--out is required")
    log = args.out / "experiment.json"
    if log.exists():
        runner.ensure_same(st.read(log), config, "length experiment")
    elif args.verify:
        raise FileNotFoundError(log)
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("select a separate empty output folder")
    else:
        st.json_file(log, config)
    if args.verify:
        for job in tasks:
            if not runner.complete(
                args.out / "runs" / job["name"], job, config["id"], True
            ):
                raise ValueError(job["name"])
        print("all", len(tasks), "fits and files present")
        return
    run = Sweep(args.out, config["recipe"], config["id"], True, st.setup(True))
    for j in tasks:
        run.step(j)


if __name__ == "__main__":
    main()
