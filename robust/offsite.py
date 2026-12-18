"""Counts for the descriptive cross-specimen *generator* transfer exercise.

Supply --runs to extract the data from the portability run. Otherwise
recompute the table from the compact release (no images or GPU needed).
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from collect import BASE, CORES, read, training, cohort, ref_scores, write_csv, hobj
from collect import MATCH, SCORES, expose, load_csv, check_fields, check_lock


def plan():
    from hashlib import sha256

    r = read(BASE / "robust" / "portability.json")
    assert hobj({k: v for k, v in r.items() if k != "id"}) == r["id"]
    assert r["parent"] == check_lock()["id"]
    for file, digest in r["sources"].items():
        s = (BASE / "robust" / file).read_text(encoding="utf8")
        assert sha256(s.encode()).hexdigest() == digest
    assert r["source_size"] == 4 and r["source_draw"] == 0
    assert all(g["stop"] == 8 for g in r["recipe"]["groups"])
    return r


def extract(root, out):
    from portability import description, runner, st

    header = read(root / "experiment.json")
    spec = plan()
    assert description() == header["plan"] == spec
    rows, cm, inst, tapes = [], [], [], []
    for job in runner.jobs(spec["recipe"]):
        folder = root / "runs" / job["name"]
        assert runner.complete(folder, job, spec["id"], True)
        record = read(folder / "result.json")
        name = job["episode"].core
        start = job["method"].split("_")[1]
        _, fit = training(record)
        assert fit["gen_digest"] == header["origins"][start]
        assert fit["gen_steps"] == 0 and fit["gen_s"] == 0.0
        assert fit["tube_max"] < 2e-5
        assert (
            record["supply"]["model"]["generator"]["origin"]
            == cohort.episode(start, 0, 4).key
        )
        t = record["measurements"][name]
        assert t["sections"] == [name + "/" + str(i) for i in cohort.scan_test(name)]
        with np.load(folder / "counts.npz", allow_pickle=False) as f:
            cm.append(f[name + "_cm"])
            inst.append(f[name + "_objects"])
            tapes.append(f["exposure"])
            assert np.isfinite(f["loss"]).all()
        keep = [
            "item",
            "reader_digest",
            "views_digest",
            "gen_digest",
            "offline_s",
            "fit_s",
            "test_s",
            "tube_max",
            "tube_mae",
            "oil_pixel_mae",
            "editable_share",
        ]
        rows.append(
            dict(
                **{k: fit[k] for k in (*MATCH, *keep) if k != "seen_oil_by_step_sha"},
                origin=start,
                seen_oil_by_step_sha=expose(tapes[-1]),
                **{k: t["scores"][k] for k in SCORES},
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "offsite.csv", rows)
    st.array_file(
        out / "offsite.npz",
        cm=np.stack(cm),
        objects=np.stack(inst),
        tape=np.stack(tapes),
    )


def verify(out):
    spec = plan()
    table = load_csv(out / "offsite.csv")
    fit = {r["item"]: r for r in load_csv(out / "fits.csv")}
    ref = {r["item"]: r for r in load_csv(out / "scores.csv") if r["mode"] == "same"}
    with np.load(out / "counts.npz", allow_pickle=False) as f:
        truth = f["sections"]
    with np.load(out / "offsite.npz", allow_pickle=False) as f:
        cm, obj, tape = (f[k] for k in ("cm", "objects", "tape"))
    assert cm.shape == (48, 56, 8, 8) and obj.shape == (48, 56, 5, 3)
    assert tape.shape == (48, spec["recipe"]["readers"]["u"]["steps"], 8)
    assert (tape.sum(axis=2) == 6 * 160**2).all()
    assert (cm >= 0).all() and (obj >= 0).all() and (tape >= 0).all()
    data = []
    seen = set()
    for i, r in enumerate(table):
        s, c, b = r["origin"], r["source"], int(r["block"])
        assert s in CORES and c in CORES and s != c and 0 <= b < 8
        assert (s, c, b) not in seen
        seen.add((s, c, b))
        ep = cohort.episode(c, b, 4)
        k0 = cohort.episode(s, 0, 4).key + "/u/graft"
        assert r["item"] == ep.key + "/u/from_" + s
        assert r["gen_digest"] == fit[k0]["gen_digest"]
        assert int(r["seed"]) == ep.seed and float(r["tube_max"]) < 2e-5
        assert r["seen_oil_by_step_sha"] == expose(tape[i])
        x = ref_scores(cm[i], obj[i])
        check_fields(r, {k: x[k] for k in SCORES})
        d = dict(origin=s, source=c, block=b)
        d.update({"external_" + k: x[k] for k in SCORES})
        for arm in ["layout", "graft"]:
            j = ep.key + "/u/" + arm
            assert all(r[key] == fit[j][key] for key in MATCH)
            assert r["views_digest"] != fit[j]["views_digest"]
            idx = int(ref[j]["start"])
            section = truth[idx : idx + 56]
            np.testing.assert_array_equal(section[:, 0], cohort.scan_test(c))
            np.testing.assert_array_equal(
                section[:, 1:65].reshape(-1, 8, 8).sum(2), cm[i].sum(2)
            )
            np.testing.assert_array_equal(
                section[:, 65:].reshape(-1, 5, 3)[:, :, 0], obj[i, :, :, 0]
            )
            d.update({arm + "_" + k: float(ref[j][k]) for k in SCORES})
        data.append(d)
    assert len(seen) == 48
    for s in CORES:
        for c in CORES:
            if c == s:
                continue
            h = [r for r in data if r["origin"] == s and r["source"] == c]
            print(
                s,
                "->",
                c,
                "draws",
                len(h),
                *(
                    k + " %.4f" % np.mean([a[k] for a in h])
                    for k in ("layout_oil5", "graft_oil5", "external_oil5")
                ),
            )
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--tables", type=Path, default=BASE / "results")
    args = ap.parse_args()
    if args.runs:
        extract(args.runs, args.tables)
    verify(args.tables)
