"""Transfer the augmenter, not the segmenter. Additional descriptive study.

For each of six directed pairs of rocks, use the first generator trained
on the origin to render eight new layouts from each of the first eight
four-section draws on the destination. The destination U-Net starts from
scratch. It never trains on a source pair or adjusts on the test images.
No polarity reversal or further optimization of the generator is applied.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import cohort, interfaces, protocol, runner, supply, network
import storefront as st

NAME = "graft_rim_tube_8_12_0"
FILENAME = "generator_" + NAME + ".pt"
N = 8


def description():
    d = BASE / "code"
    plan = protocol.verify(d / "recipe.json", d / "lock.json")
    cfg = plan["recipe"]
    spec = dict(
        use="augmenter_transfer",
        deterministic=True,
        supply=cfg["supply"],
        readers={"u": cfg["readers"]["u"]},
        groups=[
            dict(
                tag="offsite",
                cores=[t],
                n=[4],
                readers=["u"],
                arms=["from_" + s for s in cohort.CORES if s != t],
                stop=N,
            )
            for t in cohort.CORES
        ],
    )
    head = dict(
        parent=plan["id"],
        source_draw=0,
        source_size=4,
        recipe=spec,
        sources={"portability.py": st.source_hash(__file__)},
    )
    return dict(**head, id=st.fingerprint(head))


def load_prior(root, src, plan):
    """A refit on a different device can provide different but documented weights."""
    key = cohort.episode(src, plan["source_draw"], plan["source_size"]).key
    if root is None:
        meta = st.read(BASE / "weights" / "index.json")[key]
        assert meta["lock"] == plan["parent"]
        path = BASE / "weights" / key / FILENAME
        wanted = meta[FILENAME]
        expect, sign = wanted["sha256"], wanted["signature"]
    else:
        meta = st.read(root / "runs" / key / "u" / "graft" / "result.json")
        assert meta["lock"] == plan["parent"]
        assert meta["job"]["key"] == key + "/u/graft"
        wanted = meta["supply"]["model"]["generator"]
        expect, sign = wanted["sha256"], wanted["weights"]
        path = root / "generators" / key / FILENAME
    if st.sha(path) != expect:
        raise ValueError("incorrect generator for " + key)
    weights = torch.load(path, weights_only=True, map_location="cpu")
    test = network.RenderNet(12, 2)
    test.load_state_dict(weights, strict=True)
    if st.network_hash(test) != sign or not all(
        torch.isfinite(v).all() for v in weights.values()
    ):
        raise ValueError("generator tensors for " + key)
    return key, sign, weights


class LocalData(supply.Bank):
    def renderer(self, key, factory):
        assert key == NAME
        origin, digest, state = self.prior
        net = factory()
        net.net.load_state_dict(state, strict=True)
        net.net.eval()
        net.net.requires_grad_(False)
        assert st.network_hash(net.net) == digest
        self.generators[key] = dict(
            origin=origin,
            weights=digest,
            steps=0,
            fit_s=0.0,
            params=sum(p.numel() for p in net.net.parameters()),
        )
        return net


class UsePrior(runner.Runner):
    def group(self, job):
        self.bank = self.batch = None
        gc.collect()
        torch.cuda.empty_cache()
        src = job["method"].removeprefix("from_")
        ep = job["episode"]
        assert src in cohort.CORES and src != ep.core and ep.labels == 4
        assert job["scans"] == (ep.core,)
        self.bank = b = LocalData(ep, options=job["options"])
        b.prior = self.sources[src]
        torch.cuda.reset_peak_memory_stats()
        tic = st.stamp()
        self.batch = b.make("graft")
        elapsed = st.stamp() - tic
        rec = self.batch.record
        assert rec["generator"]["origin"] == cohort.episode(src, 0, 4).key
        self.meta = dict(
            offline_s=elapsed,
            cold_fit_s=0.0,
            view_s=elapsed,
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
            online=None,
            model=rec,
            **supply.summary(self.batch),
        )
        self.histograms = interfaces.measure(self.batch.pairs)
        return b, self.batch


def replay(ori, plan):
    # As a positive control restore each local model and replay its own images.
    st.setup(True)
    for k in cohort.CORES:
        ep = cohort.episode(k, 0, 4)
        b = LocalData(ep, options=plan["recipe"]["supply"])
        b.prior = load_prior(ori, k, plan)
        batch = b.make("graft")
        desc = supply.summary(batch)
        actual = st.read(ori / "runs" / ep.key / "u" / "graft" / "result.json")[
            "supply"
        ]
        for label in ("size", "hashes", "oil_geometry"):
            runner.ensure_same(desc[label], actual[label], "local " + label)
        runner.ensure_same(
            batch.record["placement_id"], actual["model"]["placement_id"], "positions"
        )
        print(k, desc["size"], "training pairs reproduced", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="main run directory, or omit to use published weights"
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--draw", type=int, nargs="+")
    g = parser.add_mutually_exclusive_group()
    for opt in ["record", "check", "replay", "verify"]:
        g.add_argument("--" + opt, action="store_true")
    args = parser.parse_args()
    plan = description()
    meta = BASE / "robust" / "portability.json"
    if args.record:
        if meta.exists():
            raise FileExistsError(meta)
        st.json_file(meta, plan)
        print(plan["id"])
        return
    runner.ensure_same(plan, st.read(meta), "portability plan")
    if args.root:
        os.environ["ROCK_CT"] = str(args.root.resolve())
    alljobs = list(runner.jobs(plan["recipe"]))
    expected = {
        (c, s, i)
        for i in range(N)
        for c in cohort.CORES
        for s in cohort.CORES
        if c != s
    }
    assert len(alljobs) == len(expected)
    assert {
        (j["episode"].core, j["method"][-1], j["episode"].draw) for j in alljobs
    } == expected
    torch.set_num_threads(2)
    if args.replay:
        if not args.runs:
            parser.error("replay needs the main run directory")
        replay(args.runs, plan)
        return
    chosen = [j for j in alljobs if not args.draw or j["episode"].draw in args.draw]
    if not chosen:
        parser.error("no such jobs")
    src = {k: load_prior(args.runs, k, plan) for k in cohort.CORES}
    print(plan["id"], len(chosen), "fits", flush=True)
    if args.check:
        print("origin tensors:", [(k, src[k][1][:12]) for k in src])
        return
    if not args.out:
        parser.error("supply a separate output directory")
    header = args.out / "experiment.json"
    record = dict(plan=plan, origins={k: src[k][1] for k in src})
    if header.exists():
        runner.ensure_same(st.read(header), record, "active experiment")
    elif args.verify:
        raise FileNotFoundError(header)
    elif args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    else:
        st.json_file(header, record)
    if args.verify:
        for j in chosen:
            if not runner.complete(args.out / "runs" / j["name"], j, plan["id"], True):
                raise FileNotFoundError(j["name"])
        print("all selected files verified")
        return
    run = UsePrior(args.out, plan["recipe"], plan["id"], True, st.setup(True))
    run.sources = src
    for job in chosen:
        run.step(job)


if __name__ == "__main__":
    main()
