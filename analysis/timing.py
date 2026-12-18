"""Single-worker timing with fresh banks, untimed input and no test-stack access.

Run after the grid, on the same system, without another active training job.
The first-draw model parameters, pairs and oil exposure per update must
match the first-draw rows in fits.csv. Does not replace a stored result.
"""

from __future__ import annotations
import argparse, gc, hashlib, os
from pathlib import Path
import numpy as np
from metrics import BASE, cohort, write_csv, read
from verify_tables import check_lock, load_csv

OPS = (
    ("d4", "u"),
    ("layout", "u"),
    ("wide", "u"),
    ("fixed", "u"),
    ("redraw", "u"),
    ("graft", "u"),
    ("d4", "long"),
    ("layout", "long"),
    ("graft", "long"),
)
RUNTIME = "timing.csv"


def expected():
    for j, core in enumerate(cohort.CORES):
        order = OPS[2 * j :] + OPS[: 2 * j]
        for i, (arm, reader) in enumerate(order):
            e = cohort.episode(core, 0, 4)
            yield dict(
                item=f"{e.key}/{reader}/{arm}",
                order=i,
                source=core,
                arm=arm,
                reader=reader,
            )


def measure(job, plan):
    import torch
    import supply, learner
    import storefront as st

    gc.collect()
    torch.cuda.empty_cache()
    e = cohort.episode(job["source"], 0, 4)
    b = supply.Bank(e, options=plan["supply"])
    cfg = learner.Settings(**plan["readers"][job["reader"]])
    # Only numerical construction/fitting and sampling inside this interval.
    torch.cuda.reset_peak_memory_stats()
    t0 = st.stamp()
    aug = b.make(job["arm"])
    t1 = st.stamp()
    peak = torch.cuda.max_memory_allocated() / 1e6
    obs = supply.summary(aug)
    g = aug.record.get("generator")
    fit = g["fit_s"] if g else 0.0
    if g:
        assert g["weights"] and g["steps"] == 1500 and len(b.generators) == 1
    if aug.pairs is None:
        assert job["arm"] == "d4"
    else:
        assert len(aug.pairs) == 8
    # Simulate an offline pipeline, releasing the generator before fitting.
    b.renderers.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t2 = st.stamp()
    net, trace = learner.fit(cfg, b.real, b.support, b.seed, aug.pairs, aug.warp)
    t3 = st.stamp()
    peak2 = torch.cuda.max_memory_allocated() / 1e6
    train = t3 - t2
    gen = t1 - t0 if aug.pairs is not None else 0.0
    assert gen >= fit >= 0.0 and train > 0.0
    return dict(
        **job,
        steps=cfg.steps,
        gen_params=g["params"] if g else 0,
        gen_s=fit,
        draw_s=gen - fit,
        all_aux_s=gen,
        reader_s=train,
        total_s=gen + train,
        synth_MB=peak,
        reader_MB=peak2,
        params=sum(v.numel() for v in net.parameters()),
        training_digest=st.fingerprint(b.inputs),
        gen_digest=g["weights"] if g else "",
        views_digest=st.fingerprint(obs["hashes"]) if obs else "",
        reader_digest=st.network_hash(net),
        seen_oil_by_step_sha=hashlib.sha256(
            trace[:, 5:].astype("<i4").tobytes()
        ).hexdigest(),
    )


def export(root, out):
    import storefront as st

    if (out / RUNTIME).exists():
        raise FileExistsError(out / RUNTIME)
    if root is not None:
        os.environ["ROCK_CT"] = str(root.resolve())
    env = st.setup(True)
    st.json_file(out / "timing_env.json", env)
    plan = check_lock()["recipe"]
    # Initialize CUDA, compile the window sampler and run both networks once.
    warm = next(r for r in expected() if r["arm"] == "graft")
    print("Warm-up on", warm["item"], flush=True)
    measure(warm, plan)
    rows = []
    for job in expected():
        row = measure(job, plan)
        print(
            job["item"],
            *(f"{row[k]:.2f}" for k in ("all_aux_s", "reader_s", "total_s")),
            flush=True,
        )
        rows.append(row)
        # The partial log can be used to troubleshoot a stopped timing run.
        st.json_file(out / "timing_partial.json", rows)
    write_csv(out / RUNTIME, rows)


def check(folder):
    check_lock()
    machine = read(folder / "timing_env.json")
    timings = load_csv(folder / RUNTIME)
    reference = {r["item"]: r for r in load_csv(folder / "fits.csv")}
    for row, goal in zip(timings, expected(), strict=True):
        item = goal["item"]
        orig = reference[item]
        for k, x in goal.items():
            assert row[k] == str(x), (item, k)
        for name in (
            "views_digest",
            "gen_digest",
            "reader_digest",
            "training_digest",
            "steps",
            "params",
            "seen_oil_by_step_sha",
        ):
            if row[name] != orig[name]:
                raise ValueError(f"timed and grid {name} differ: {item}")
        assert int(row["gen_params"]) == int(orig["gen_params"] or 0)
        assert np.isclose(
            float(row["gen_s"]) + float(row["draw_s"]), float(row["all_aux_s"])
        )
        assert np.isclose(
            float(row["all_aux_s"]) + float(row["reader_s"]), float(row["total_s"])
        )
        assert float(row["reader_MB"]) > 0 and float(row["reader_s"]) > 0
    print("Verified", len(timings), "fresh runs on", machine["gpu"])
    return timings


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    a = p.parse_args()
    if a.measure:
        export(a.root, a.tables)
    check(a.tables)
