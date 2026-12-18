"""Train, evaluate and export per-section confusion counts.

Running without --lock only uses development sections. A locked experiment
uses the exact recipe and implementation recorded by protocol.py. All file
names in manifests are relative to the supplied output and data roots.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import sys, time, os, gc
import numpy as np, torch
import cohort, corpus, learner, supply
import interfaces
import storefront as st


def expand(recipe, final=True):
    seen = set()
    r = recipe["readers"]
    for group in recipe["groups"]:
        for i in range(group.get("start", 0), group["stop"]):
            for n in group["n"]:
                for c in group.get("cores", cohort.CORES):
                    e = cohort.episode(c, i if final else i + 10000, n)
                    for method in group["arms"]:
                        for v in group["readers"]:
                            config = learner.Settings(**r[v])
                            name = "/".join((e.key, v, method))
                            if name in seen:
                                raise ValueError("duplicate task " + name)
                            seen.add(name)
                            scans = (c,)
                            if i < group.get("stage", 0):
                                scans += cohort.TRANSFER[c]
                            if group.get("cross"):
                                scans += tuple(k for k in cohort.CORES if k != c)
                            options = {**recipe.get("supply", {}), **group.get("supply", {})}
                            keep = i < group.get("save", 0) and method in group.get(
                                "keep", group["arms"]
                            )
                            yield dict(
                                name=name,
                                tag=group["tag"],
                                episode=e,
                                method=method,
                                reader=v,
                                config=config,
                                scans=scans,
                                options=options,
                                keep=keep,
                                case=i < group.get("example", 0),
                            )


def priority(j):
    e = j["episode"]
    return e.draw, e.labels != 4, e.labels, e.core, st.fingerprint(j["options"]), j["method"]


def jobs(recipe, final=True):
    # Adjacent readers share the very same generated panels, not just their seeds.
    plan = sorted(expand(recipe, final), key=priority)
    show = {j["episode"].key for j in plan if j["case"] or j["keep"]}
    for j in plan:
        j["keep_gen"] = j["episode"].key in show
        yield j


def job_id(item):
    return dict(
        key=item["name"],
        group=item["tag"],
        reader=item["reader"],
        method=item["method"],
        episode=item["episode"].properties(),
        config=asdict(item["config"]),
        options=item["options"],
        scans=item["scans"],
        keep=item["keep"],
        example=item["case"],
    )


def ensure_same(a, b, what):
    if st.fingerprint(a) != st.fingerprint(b):
        raise ValueError(f"{what} changed; use a new output directory")


def complete(path, job, token, check=False):
    p = path / "result.json"
    if not p.exists():
        return False
    info = st.read(p)
    ensure_same(info["job"], job_id(job), job["name"])
    if info["lock"] != token:
        raise ValueError("results belong to another experiment: " + job["name"])
    for name, digest in info["files"].items():
        f = path / name
        if not f.is_file():
            raise FileNotFoundError(f)
        if check and st.sha(f) != digest:
            raise ValueError("artifact mismatch " + str(f))
    return True


def save_examples(root, bank, batch, job):
    # Author-side only: raw and transformed source data are never part of the result release.
    panels = {}
    for prefix, arr in [("fitted", bank.real), ("aux", batch.pairs or [])]:
        for j, (x, y) in enumerate(arr[:2]):
            panels[f"{prefix}_x_{j}"] = x
            panels[f"{prefix}_y_{j}"] = y
    return st.array_file(root / "training.npz", **panels)


class Runner:
    def __init__(self, root, recipe, tag, final, env, save_all=False):
        self.root = root
        self.recipe = recipe
        self.tag = tag
        self.env = env
        self.save_all = save_all
        self.lookup = corpus.Evaluation(final)
        self.edge_cache = {}
        self.current = None
        self.loaded = None
        self.bank = None
        self.batch = None
        self.meta = {}
        self.final = final

    def group(self, job):
        e = job["episode"]
        key = e.key, job["options"]
        if key != self.current:
            self.batch = None
            self.bank = None
            self.loaded = None
            gc.collect()
            torch.cuda.empty_cache()
            out = self.root / "generators" / e.key if (job["keep_gen"] or self.save_all) else None
            self.bank = supply.Bank(e, save=out, cache=self.root / "cache", options=job["options"])
            self.current = key
        if self.loaded != job["method"]:
            self.batch = None
            torch.cuda.reset_peak_memory_stats()
            tic = st.stamp()
            before = set(self.bank.generators)
            self.batch = self.bank.make(job["method"])
            dt = st.stamp() - tic
            added = sum(t["fit_s"] for k, t in self.bank.generators.items() if k not in before)
            self.meta = dict(
                offline_s=dt,
                cold_fit_s=added,
                view_s=dt - added,
                peak_mb=torch.cuda.max_memory_allocated() / 1e6,
                online=self.batch.warp,
                model=self.batch.record,
                **supply.summary(self.batch),
            )
            self.histograms = {}
            if self.batch.pairs or job["method"] == "d4":
                self.histograms = interfaces.measure(self.batch.pairs or self.bank.real)
            self.loaded = job["method"]
        return self.bank, self.batch

    def step(self, job):
        folder = self.root / "runs" / job["name"]
        if complete(folder, job, self.tag):
            return False
        start = st.stamp()
        bank, batch = self.group(job)
        cfg = job["config"]
        torch.cuda.reset_peak_memory_stats()
        t0 = st.stamp()
        # LR-ASPP uses differentiable bilinear resize in its decoder. Use
        # deterministic accumulation for that reader in addition to cuDNN.
        prev = torch.are_deterministic_algorithms_enabled()
        try:
            if cfg.arch == "lr" and self.recipe.get("deterministic", False):
                torch.use_deterministic_algorithms(True)
            model, trace = learner.fit(
                cfg, bank.real, bank.support, bank.seed, batch.pairs, batch.warp
            )
        finally:
            torch.use_deterministic_algorithms(prev)
        t1 = st.stamp()
        peak = torch.cuda.max_memory_allocated() / 1e6
        model_hash = st.network_hash(model)
        results = {}
        exposure = trace[:, 2:].astype(np.int32)
        assert exposure.shape == (cfg.steps, 8) and np.all(
            exposure.sum(1) == cfg.patch**2 * cfg.batch
        )
        arrays = {"loss": trace[:, :2], "exposure": exposure, **self.histograms}
        images = {}
        files = {}
        # Evaluation images and labels are not requested until the reader is fitted.
        for c in job["scans"]:
            rows = self.lookup.pairs(c)
            train = set(bank.inputs)
            if any(k.split("/")[0] != job["episode"].core for k in train):
                raise ValueError("unexpected training core")
            if not train.isdisjoint(corpus.inventory(rows)):
                raise ValueError("overlap with evaluation")
            if cohort.SCANS[c] != job["episode"].core and any(
                key.split("/")[0] == c for key in train
            ):
                raise ValueError("cannot extrapolate to a training core")
            record = []
            if job["case"] and c == job["episode"].core:
                record = [r.key for r in rows]
            scores, cm, preds, instances, zones = learner.evaluate(
                model,
                rows,
                bank.scale,
                cfg.shrink,
                record,
                objects=True,
                batch=2,
                edge_cache=self.edge_cache,
            )
            if not np.all(cm.sum((1, 2)) == np.prod(rows[0].x.shape)):
                raise ValueError("pixel count")
            arrays[c + "_cm"] = cm
            arrays[c + "_objects"] = instances
            arrays[c + "_zones"] = zones
            images.update({k.replace("/", "_"): v for k, v in preds.items()})
            results[c] = dict(
                scores=scores,
                sections=[r.key for r in rows],
                reference=st.fingerprint(corpus.inventory(rows)),
            )
            st_file = self.root / "references" / (c + ".json")
            if not st_file.exists():
                st.json_file(st_file, corpus.inventory(rows))
            else:
                ensure_same(st.read(st_file), corpus.inventory(rows), "reference")
        t2 = st.stamp()
        if self.save_all or job["keep"]:
            files["reader.pt"] = st.tensor_file(folder / "reader.pt", model.state_dict())
        if images:
            files["predictions.npz"] = st.array_file(folder / "predictions.npz", **images)
            files["training.npz"] = save_examples(folder, bank, batch, job)
        files["counts.npz"] = st.array_file(folder / "counts.npz", **arrays)
        rec = dict(
            lock=self.tag,
            job=job_id(job),
            env=self.env,
            training=bank.inputs,
            scale=asdict(bank.scale),
            pixels=[np.bincount(t.y.ravel(), minlength=8) for t in bank.support],
            supply=self.meta,
            model=model_hash,
            nparams=sum(x.numel() for x in model.parameters()),
            fit_s=t1 - t0,
            score_s=t2 - t1,
            total_s=st.stamp() - start,
            peak_mb=peak,
            measurements=results,
            files=files,
        )
        st.json_file(folder / "result.json", rec)
        z = results[job["episode"].core]["scores"]
        print(
            job["name"],
            time.strftime("%H:%M:%S"),
            "%.3f %.3f %.3f %.3f s=%.2f+%.2f+%.2f"
            % (z["oil5"], z["all8"], z["oil"], z["profile_tv"], t0 - start, t1 - t0, t2 - t1),
            flush=True,
        )
        return True


def select(j, params):
    e = j["episode"]
    if params.tag and j["tag"] not in params.tag:
        return False
    if params.draw and e.draw % 10000 not in params.draw:
        return False
    if e.core not in params.cores:
        return False
    if params.arms and j["method"] not in params.arms:
        return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="scans root; alternative: ROCK_CT")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--recipe", required=True, type=Path)
    p.add_argument("--lock", type=Path, help="for the specified final evaluation only")
    p.add_argument("--tag", nargs="+")
    p.add_argument("--cores", default="PBW")
    p.add_argument("--draw", type=int, nargs="+")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--save-all", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--verify", action="store_true")
    opts = p.parse_args()
    if opts.root:
        os.environ["ROCK_CT"] = str(opts.root.resolve())
    final = opts.lock is not None
    recipe = st.read(opts.recipe)
    grid = list(jobs(recipe, final))
    sel = [j for j in grid if select(j, opts)]
    if not sel:
        raise ValueError("empty list of jobs")
    if final:
        import protocol

        lock = protocol.verify(opts.recipe, opts.lock)
        token = lock["id"]
    else:
        token = st.fingerprint(dict(code=st.freeze_code(), recipe=recipe, dataset="pilot"))
    print("Final" if final else "Development", token, len(sel), "of", len(grid), flush=True)
    if opts.list:
        for j in sel:
            print(j["name"], j["episode"].support, j["scans"])
        return
    if opts.verify:
        missing = [
            j["name"] for j in sel if not complete(opts.out / "runs" / j["name"], j, token, True)
        ]
        print("missing", len(missing), missing[:10])
        if missing:
            sys.exit(2)
        return
    control = opts.out / "experiment.json"
    run_header = dict(lock=token, recipe=recipe, final=final, code=st.freeze_code())
    if control.exists():
        ensure_same(st.read(control), run_header, "experiment")
    else:
        st.json_file(control, run_header)
    env = st.setup(recipe.get("deterministic", False))
    print(st.dump(env), flush=True)
    engine = Runner(opts.out, recipe, token, final, env, opts.save_all)
    count = 0
    for j in sel:
        if engine.step(j):
            count += 1
        if opts.limit and count >= opts.limit:
            break
    print("new fits", count, flush=True)


if __name__ == "__main__":
    main()
