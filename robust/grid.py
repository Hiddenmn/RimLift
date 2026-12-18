"""Recount the reader-grid translation exercise from the saved section counts."""

from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from collect import BASE, CORES, read, training, cohort, ref_scores, write_csv, hobj
from collect import MATCH, SCORES, expose, load_csv, check_fields, check_lock


SAME = tuple(k for k in MATCH if k not in ("seen_oil_by_step_sha", "reader")) + (
    "gen_digest",
    "views_digest",
)


def plan():
    v = read(BASE / "robust" / "offset.json")
    assert v["id"] == hobj({k: x for k, x in v.items() if k != "id"})
    primary = check_lock()
    assert v["parent"] == primary["id"]
    assert v["recipe"]["readers"]["shift"] == primary["recipe"]["readers"]["u"]
    assert v["recipe"]["groups"][0]["stop"] == 8
    for file, digest in v["sources"].items():
        assert (
            sha256(
                (BASE / "robust" / file).read_text(encoding="utf8").encode()
            ).hexdigest()
            == digest
        )
    return v


def extract(root, out):
    from offset import description, runner

    v = plan()
    assert v == description() == read(root / "experiment.json")
    rows = []
    cm, obj, obs = [], [], []
    for job in runner.jobs(v["recipe"]):
        d = root / "runs" / job["name"]
        assert runner.complete(d, job, v["id"], True)
        rec = read(d / "result.json")
        scan = job["episode"].core
        # Four identical material counts per record enter the class weights.
        freq = np.asarray(rec["pixels"])
        assert freq.shape == (16, 8)
        np.testing.assert_array_equal(freq, np.repeat(freq[::4], 4, axis=0))
        assert rec["supply"]["n_offsets"] == 4
        _, t = training(dict(rec, pixels=rec["pixels"][::4]))
        y = rec["measurements"][scan]
        assert y["sections"] == [scan + "/" + str(k) for k in cohort.scan_test(scan)]
        with np.load(d / "counts.npz", allow_pickle=False) as f:
            cm.append(f[scan + "_cm"])
            obj.append(f[scan + "_objects"])
            obs.append(f["exposure"])
            assert np.isfinite(f["loss"]).all()
        keys = (
            *SAME,
            "item",
            "arm",
            "reader",
            "reader_digest",
            "offline_s",
            "fit_s",
            "test_s",
        )
        rows.append(
            dict(
                **{k: t.get(k) for k in keys},
                shifted_oil=rec["supply"]["shifted_oil"],
                seen_oil_by_step_sha=expose(obs[-1]),
                **{k: y["scores"][k] for k in SCORES},
            )
        )
    write_csv(out / "offset.csv", rows)
    np.savez_compressed(
        out / "offset.npz", cm=np.stack(cm), objects=np.stack(obj), tape=np.stack(obs)
    )


def verify(out):
    v = plan()
    data = load_csv(out / "offset.csv")
    fits = {r["item"]: r for r in load_csv(out / "fits.csv")}
    scores = {r["item"]: r for r in load_csv(out / "scores.csv") if r["mode"] == "same"}
    with np.load(out / "counts.npz", allow_pickle=False) as f:
        truth = f["sections"]
    with np.load(out / "offset.npz", allow_pickle=False) as f:
        cm, obj, tape = (f[k] for k in ("cm", "objects", "tape"))
    assert len(data) == 72
    assert cm.shape == (72, 56, 8, 8) and obj.shape == (72, 56, 5, 3)
    assert tape.shape == (72, v["recipe"]["readers"]["shift"]["steps"], 8)
    assert (tape >= 0).all() and (tape.sum(-1) == 6 * 160**2).all()
    assert (cm >= 0).all() and (obj >= 0).all()
    original = {}
    for i, r in enumerate(data):
        e = cohort.episode(r["source"], int(r["block"]), 4)
        assert e.core in CORES and 0 <= e.draw < 8 and r["reader"] == "shift"
        assert r["arm"] in ("d4", "layout", "graft")
        assert r["item"] == e.key + "/shift/" + r["arm"]
        assert r["seen_oil_by_step_sha"] == expose(tape[i])
        j = e.key + "/u/" + r["arm"]
        assert all(r[k] == fits[j][k] for k in SAME)
        assert (j not in original) and (r["reader_digest"] != fits[j]["reader_digest"])
        q = ref_scores(cm[i], obj[i])
        check_fields(r, {k: q[k] for k in SCORES})
        a = int(scores[j]["start"])
        truth_i = truth[a : a + 56]
        np.testing.assert_array_equal(truth_i[:, 0], cohort.scan_test(e.core))
        np.testing.assert_array_equal(
            truth_i[:, 1:65].reshape(-1, 8, 8).sum(2), cm[i].sum(2)
        )
        np.testing.assert_array_equal(
            truth_i[:, 65:].reshape(-1, 5, 3)[:, :, 0], obj[i, :, :, 0]
        )
        original[j] = r
    comparisons = []
    for core in CORES:
        for block in range(8):
            e = cohort.episode(core, block, 4)
            d = dict(source=core, block=block)
            for a in ("d4", "layout", "graft"):
                key = e.key + "/u/" + a
                d.update(
                    {"fixed_" + a + "_" + k: float(scores[key][k]) for k in SCORES}
                )
                d.update(
                    {"shift_" + a + "_" + k: float(original[key][k]) for k in SCORES}
                )
            for h in ("shifted_oil", "seen_oil_by_step_sha"):
                k = e.key + "/u/"
                assert original[k + "layout"][h] == original[k + "graft"][h]
            comparisons.append(d)
        print(
            core,
            "mIoU with grid shifts",
            *(
                "%.4f"
                % np.mean(
                    [
                        d["shift_" + arm + "_oil5"]
                        for d in comparisons
                        if d["source"] == core
                    ]
                )
                for arm in ("d4", "layout", "graft")
            ),
        )
    return comparisons


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--tables", type=Path, default=BASE / "results")
    a = ap.parse_args()
    if a.runs:
        extract(a.runs, a.tables)
    verify(a.tables)
