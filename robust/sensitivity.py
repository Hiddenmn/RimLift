"""Supplemental matched replacement check. Never writes to the primary run.

The first 16 layout draws are compared descriptively, not included in
any planned family of tests. All training and scoring operations use
the same frozen reader code and protocol as the main study.
"""

from __future__ import annotations
import argparse, gc, os
from pathlib import Path
import numpy as np
import torch, cv2
from texture import BASE, make, supply
import protocol, runner, interfaces
import storefront as st


def description():
    coding = BASE / "code"
    plan = protocol.verify(coding / "recipe.json", coding / "lock.json")
    cfg = plan["recipe"]
    test = dict(
        use="sensitivity",
        deterministic=True,
        supply=cfg["supply"],
        readers={"u": cfg["readers"]["u"]},
        groups=[
            dict(
                tag="sensitivity_texture",
                n=[4],
                readers=["u"],
                arms=["texture"],
                stop=16,
                save=1,
                example=1,
            )
        ],
    )
    body = dict(
        parent=plan["id"],
        recipe=test,
        sources={
            name: st.source_hash(BASE / "robust" / name)
            for name in ("texture.py", "sensitivity.py")
        },
    )
    return dict(**body, id=st.fingerprint(body))


class Check(runner.Runner):
    def group(self, job):
        self.bank = None
        self.batch = None
        gc.collect()
        torch.cuda.empty_cache()
        self.bank = b = supply.Bank(job["episode"], options=job["options"])
        assert job["method"] == "texture"
        torch.cuda.reset_peak_memory_stats()
        t0 = st.stamp()
        self.batch = make(b)
        elapsed = st.stamp() - t0
        self.meta = dict(
            offline_s=elapsed,
            cold_fit_s=0.0,
            view_s=elapsed,
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
            online=None,
            model=self.batch.record,
            **supply.summary(self.batch),
        )
        self.histograms = interfaces.measure(self.batch.pairs)
        return b, self.batch


def unit(sel):
    import time

    for j in sel:
        t = time.perf_counter()
        b = supply.Bank(j["episode"], options=j["options"])
        spec = b.make("layout")
        a = make(b)
        bh = supply.summary(a)
        assert bh["oil_geometry"] == supply.summary(spec)["oil_geometry"]
        assert a.record["placement_id"] == spec.record["placement_id"]
        for (orig, oy), (new, ny), p in zip(
            spec.pairs, a.pairs, b.recompose()[0], strict=True
        ):
            change = (p.base[1] >= 3) & ~p.known
            assert np.all((ny[change] > 0) & (ny[change] < 3))
            np.testing.assert_array_equal(new[~change], orig[~change])
            np.testing.assert_array_equal(ny[~change], oy[~change])
        print(
            j["name"],
            round(time.perf_counter() - t, 3),
            "s",
            sum(a.record["replaced"]),
            a.record["eligible"],
            st.fingerprint(bh["hashes"])[:16],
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
    f = BASE / "robust" / "plan.json"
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
