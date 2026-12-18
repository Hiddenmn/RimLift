"""Contact labels by oil levels on blocks excluded from the original ablations.

Cross the two conditioning choices without changing training code or
tuning anything. The both-on cell is taken from the original experiment.
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import protocol, runner, supply, graft, layout
import storefront as st

CELLS = {
    "graft_oil_free": [0, 0],
    "graft_free": [1, 0],
    "graft_oil": [0, 1],
    "graft": [1, 1],
}


def description():
    src = BASE / "code"
    parent = protocol.verify(src / "recipe.json", src / "lock.json")
    cfg = parent["recipe"]
    stop = cfg["main"]["blocks"]
    start = next(g["stop"] for g in cfg["groups"] if g["tag"] == "generators")
    assert (start, stop) == (16, 60)
    recipe = dict(
        use="joint_conditioning",
        deterministic=True,
        supply=cfg["supply"],
        readers={"u": cfg["readers"]["u"]},
        groups=[
            dict(
                tag="factorial",
                n=[4],
                readers=["u"],
                arms=list(CELLS)[:-1],
                start=start,
                stop=stop,
            )
        ],
    )
    body = dict(
        parent=parent["id"],
        recipe=recipe,
        reference="graft",
        levels=["rim labels", "constrained oil level"],
        cells=CELLS,
        columns=list(CELLS),
        comparisons={
            "both_vs_neither": [-1, 0, 0, 1],
            "rim_given_levels": [0, 0, -1, 1],
            "levels_given_rim": [0, -1, 0, 1],
            "interaction": [1, -1, -1, 1],
        },
        scope="Supplemental; set after inspecting early ablations, before any scores on blocks 16 through 59. Same three rocks and test stacks. Separate from all tests of the original design.",
        analysis="Oil-type mIoU in points. Equal weight to each rock per block. Show all four contrasts with joint 95% Bonferroni intervals (two-sided paired Student, df 43). Other outcomes descriptive. No stopping or selection.",
        sources={"factor.py": st.source_hash(__file__)},
    )
    return dict(**body, id=st.fingerprint(body))


def check_geometry(task):
    bank = supply.Bank(task["episode"], options=task["options"])
    pairs, _ = bank.recompose()
    assert len(pairs) == 8
    for p in pairs:
        oil = p.labels >= 3
        rim = (cv2.dilate(oil.astype("u1"), layout.CROSS) > 0) & ~oil
        assert rim.any()
        area = graft.district(oil, p.base[1] >= 3, 8)
        levels = {}
        for m, (r, g) in CELLS.items():
            x = bank.scale(p.intensity)
            u, ids, _, q, active = graft.prepare(
                x,
                p.labels,
                p.base[1] >= 3,
                8,
                "tube" if g else "free",
                "rim" if r else "oil",
            )
            assert np.array_equal(active, area)
            assert (q[oil] == 3).all() and np.array_equal(u[~area], x[~area])
            if r:
                assert np.array_equal(q[rim], p.labels[rim])
            else:
                assert (q[rim] == 4).all()
            expected = oil if g else np.zeros_like(oil)
            assert np.array_equal(ids > 0, expected)
            if g in levels:
                np.testing.assert_array_equal(levels[g], u)
            else:
                levels[g] = u
        assert not np.array_equal(levels[0], levels[1])
    print("Four conditions verified on", task["episode"].key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--draw", nargs="+", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.root:
        os.environ["ROCK_CT"] = str(args.root.resolve())
    spec = description()
    plan = BASE / "robust" / "factor.json"
    if args.record:
        if plan.exists():
            raise FileExistsError(plan)
        st.json_file(plan, spec)
        print(spec["id"])
        return
    runner.ensure_same(st.read(plan), spec, "factorial plan")
    all_jobs = list(runner.jobs(spec["recipe"]))
    assert len({j["name"] for j in all_jobs}) == len(all_jobs) == 396
    selected = [j for j in all_jobs if not args.draw or j["episode"].draw in args.draw]
    if not selected:
        raise ValueError("no draws")
    print(spec["id"], len(selected))
    if args.check:
        for j in selected:
            if (
                j["episode"].draw == selected[0]["episode"].draw
                and j["method"] == "graft_oil_free"
            ):
                check_geometry(j)
        return
    if not args.out:
        p.error("--out is required")
    log = args.out / "experiment.json"
    if log.exists():
        runner.ensure_same(st.read(log), spec, "factorial experiment")
    elif args.verify:
        raise FileNotFoundError(log)
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("select a separate empty output folder")
    else:
        st.json_file(log, spec)
    if args.verify:
        for j in selected:
            if not runner.complete(args.out / "runs" / j["name"], j, spec["id"], True):
                raise ValueError(j["name"])
        print("Verified", len(selected), "jobs")
        return
    engine = runner.Runner(args.out, spec["recipe"], spec["id"], True, st.setup(True))
    for j in selected:
        engine.step(j)


if __name__ == "__main__":
    main()
