"""Random one-pixel translations *before* the stride-two training grid.

This descriptive sensitivity uses the three original sets of native pairs.
No generator, reader, test grid, score, primary comparison or selection rule
changes. In each training pool, every pair is accessible at each of the four
top-left offsets in a 2 x 2 cell. Shift both the native image and the label,
then use the standard reader. Do not mix this run with the main output.
"""

from __future__ import annotations
from copy import copy
import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import protocol, runner, learner, supply
import storefront as st

SHIFTS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def description():
    coding = BASE / "code"
    plan = protocol.verify(coding / "recipe.json", coding / "lock.json")
    cfg = plan["recipe"]
    test = dict(
        use="stride_offsets",
        deterministic=True,
        supply=cfg["supply"],
        readers={"shift": cfg["readers"]["u"]},
        groups=[
            dict(
                tag="translation",
                n=[4],
                readers=["shift"],
                arms=["d4", "layout", "graft"],
                stop=8,
            )
        ],
    )
    body = dict(
        parent=plan["id"],
        recipe=test,
        offsets=[list(s) for s in SHIFTS],
        border="reflect-101",
        sources={"offset.py": st.source_hash(__file__)},
    )
    return dict(**body, id=st.fingerprint(body))


def move(x, i, j):
    if not i and not j:
        return x
    return cv2.copyMakeBorder(x, 0, i, 0, j, cv2.BORDER_REFLECT_101)[i:, j:]


def expand(pairs):
    return [(move(x, i, j), move(y, i, j)) for x, y in pairs for i, j in SHIFTS]


def visible(assets):
    """Hash the oil coordinates available for all origins on the reader grid."""
    return st.fingerprint(
        [
            st.signature((np.where(y[::2, ::2] >= 3, y[::2, ::2], 0).astype("u1"),))
            for _, y in assets
        ]
    )


def inputs(bank, batch):
    # The support records are used for class weights and the number of
    # measured slots, not to retrieve training pairs. Four copies of the
    # original counts give exactly the original class fractions. Only the
    # image and label arrays passed to learner.lower acquire a translation.
    b, a = copy(bank), copy(batch)
    b.real = expand(bank.real)
    b.support = [r for r in bank.support for _ in SHIFTS]
    if a.pairs is not None:
        a.pairs = expand(batch.pairs)
        assert len(a.pairs) == 32
    assert a.warp is None
    assert len(b.real) == len(b.support) == 16
    return b, a


class Check(runner.Runner):
    def group(self, job):
        assert not job["case"] and not job["keep"] and job["config"].shrink == 2
        b, a = inputs(*super().group(job))
        self.meta["shifted_oil"] = visible(b.real + (a.pairs or []))
        self.meta["n_offsets"] = len(SHIFTS)
        return b, a


def grid(t):
    for x, y in t:
        # Test the exact transform and the real downsampler. Pull every
        # label back to its original coordinate; reflections are redundant.
        recovered = np.empty_like(y)
        for i, j in SHIFTS:
            u, v = learner.lower(move(x, i, j), move(y, i, j), 2)
            hx, wx = y[i::2, j::2].shape
            assert u.shape == v.shape
            assert v.shape == ((y.shape[0] + 1) // 2, (y.shape[1] + 1) // 2)
            recovered[i::2, j::2] = v[:hx, :wx]
            check = np.pad(x, ((0, i), (0, j)), mode="reflect")[i:, j:]
            np.testing.assert_array_equal(check, move(x, i, j))
        np.testing.assert_array_equal(y, recovered)


def unit(sel):
    for j in sel:
        if j["method"] != "layout":
            continue
        b = supply.Bank(j["episode"], options=j["options"])
        a = b.make("layout")
        grid(b.real)
        grid(a.pairs)
        x, y = inputs(b, a)
        assert len(b.real) == 4 and len(a.pairs) == 8
        assert [t.digest for t in x.support[::4]] == [t.digest for t in b.support]
        print(
            j["name"],
            "offset coverage verified",
            visible(x.real + y.pairs)[:16],
            flush=True,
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
    f = BASE / "robust" / "offset.json"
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
