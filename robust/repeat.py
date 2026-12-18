"""Reuse one generated pair or resample the same oil layout.

Each of four measured hosts supplies the first layout from its original
two. In all arms auxiliary slots 5-8 have the same oil labels as slots
1-4. For each CT specimen and support there are three U-Net fits:
one copy per host used twice, one RimLift sample per host used twice,
and two RimLift samples per host. The latter changes both CT and free
rock/water labels. See multiplicity.py for the comparison to eight layouts.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import protocol, runner, supply
import storefront as st


def description():
    coding = BASE / "code"
    plan = protocol.verify(coding / "recipe.json", coding / "lock.json")
    cfg = plan["recipe"]
    test = dict(
        use="views_per_layout",
        deterministic=True,
        supply=cfg["supply"],
        readers={k: cfg["readers"]["u"] for k in ("one", "two")},
        groups=[
            dict(
                tag="repeat", n=[4], readers=["one"], arms=["layout", "graft"], stop=8
            ),
            dict(tag="repeat", n=[4], readers=["two"], arms=["graft"], stop=8),
        ],
    )
    body = dict(
        parent=plan["id"],
        recipe=test,
        order=[0, 1, 2, 3] * 2,
        source="First layout of each host; the second rendering uses fresh noise.",
        sources={"repeat.py": st.source_hash(__file__)},
    )
    return dict(**body, id=st.fingerprint(body))


class FourBank(supply.Bank):
    def recompose(self, amount=2.0, beta=0.5):
        raw, meta = super().recompose(amount, beta)
        assert len(self.support) == 4 and len(raw) == self.n == 8
        for i, p in enumerate(raw):
            assert (
                p.base[0] is self.support[i % 4].x
                and p.base[1] is self.support[i % 4].y
            )
        panels = raw[:4] * 2
        return panels, dict(
            meta,
            counts=meta["counts"][:4] * 2,
            placement_id=st.fingerprint([p.provenance for p in panels]),
        )


def choose(batch, method, reader):
    assert reader in {"one", "two"} and batch.warp is None
    assert len(batch.pairs) == 8
    for (x, y), (u, v) in zip(batch.pairs[:4], batch.pairs[4:], strict=True):
        assert np.array_equal(np.where(y >= 3, y, 0), np.where(v >= 3, v, 0))
        if method == "graft":
            assert not np.array_equal(x, u)
        else:
            assert method == "layout" and reader == "one"
            assert np.array_equal(x, u) and np.array_equal(y, v)
    if reader == "two":
        return batch
    m = dict(batch.record)
    if "tube_info" in m:
        m["tube_info"] = m["tube_info"][:4] * 2
    return supply.Batch(batch.pairs[:4] * 2, record=m)


class Check(runner.Runner):
    def group(self, job):
        assert not job["case"] and not job["keep"] and job["config"].shrink == 2
        e = job["episode"]
        key = e.key, job["method"]
        if key != self.current:
            self.batch = None
            self.bank = None
            gc.collect()
            torch.cuda.empty_cache()
            self.bank = FourBank(e, options=job["options"])
            torch.cuda.reset_peak_memory_stats()
            tic = st.stamp()
            self.batch = self.bank.make(job["method"])
            dt = st.stamp() - tic
            added = sum(t["fit_s"] for t in self.bank.generators.values())
            self.current = key
        else:
            dt = added = 0.0
        a = choose(self.batch, job["method"], job["reader"])
        self.meta = dict(
            offline_s=dt,
            cold_fit_s=added,
            view_s=dt - added,
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
            online=None,
            model=a.record,
            **supply.summary(a),
        )
        self.histograms = {}
        return self.bank, a


def unit(sel):
    for j in sel:
        if j["method"] != "layout":
            continue
        b = FourBank(j["episode"], options=j["options"])
        batch = b.make("layout")
        default = supply.Bank(j["episode"], options=j["options"]).make("layout")
        a = choose(batch, "layout", "one")
        hashes = supply.summary(a)["hashes"]
        assert hashes == supply.summary(default)["hashes"][:4] * 2
        assert len(set(hashes)) == 4
        other = [(x.copy(), y.copy()) for x, y in a.pairs]
        for x, y in other[4:]:
            x[0, 0] += 1
        dummy = supply.Batch(other, record={"tube_info": list(range(8))})
        assert choose(dummy, "graft", "one").record["tube_info"] == list(range(4)) * 2
        assert choose(dummy, "graft", "two").record["tube_info"] == list(range(8))
        print(j["name"], "one layout per host:", supply.summary(a)["oil_geometry"][:14])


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
    f = BASE / "robust" / "repeat.json"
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
