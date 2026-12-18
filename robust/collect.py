"""Summarize and verify the additional texture sensitivity from saved counts.

To export, supply --runs with the output of robust/sensitivity.py. Without
--runs, only the public result bundle and NumPy are needed.
"""

from pathlib import Path
import argparse, hashlib, sys
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "analysis"))
from metrics import training, read, write_csv, ref_scores, hobj, cohort
from verify_tables import load_csv, check_lock, check_fields

SOURCES = ("measured", "nearest", "texture")
MATCH = (
    "training_digest",
    "oil_geometry",
    "oil_counts_digest",
    "placement",
    "seen_oil_by_step_sha",
    "params",
    "n_aux",
    "seed",
    "source",
    "block",
    "steps",
    "reader",
)
SCORES = ("oil5", "oil", "all8", "f1_macro", "profile_tv")
COUNT = 16
CORES = "PBW"


def expose(tape):
    return hashlib.sha256(tape[:, 3:].astype("<i4").tobytes()).hexdigest()


def identify():
    plan = read(BASE / "robust" / "plan.json")
    assert plan["parent"] == check_lock()["id"]
    src = plan["sources"]
    for file, hash0 in src.items():
        f = BASE / "robust" / file
        assert (
            hashlib.sha256(f.read_text(encoding="utf8").encode()).hexdigest() == hash0
        )
    assert hobj({k: v for k, v in plan.items() if k != "id"}) == plan["id"]
    assert plan["recipe"]["groups"][0]["stop"] == COUNT
    return plan


def extract(root, out):
    from sensitivity import description, runner, st

    plan = identify()
    assert plan == description() == read(root / "experiment.json")
    data = []
    cm, objects, tape, grad = [], [], [], []
    for job in runner.jobs(plan["recipe"]):
        folder = root / "runs" / job["name"]
        assert runner.complete(folder, job, plan["id"], True)
        rec = read(folder / "result.json")
        name = job["episode"].core
        _, t = training(rec)
        m = rec["supply"]["model"]
        val = rec["measurements"][name]
        assert val["sections"] == [name + "/" + str(v) for v in cohort.scan_test(name)]
        with np.load(folder / "counts.npz", allow_pickle=False) as f:
            pix, obj, obs = f[name + "_cm"], f[name + "_objects"], f["exposure"]
            assert np.isfinite(f["loss"]).all()
        cm.append(pix)
        objects.append(obj)
        tape.append(obs)
        grad.append([m[v] for v in SOURCES])
        r = dict(
            item=t["item"],
            **{k: t[k] for k in MATCH if k != "seen_oil_by_step_sha"},
            seen_oil_by_step_sha=expose(obs),
            reader_digest=t["reader_digest"],
            views_digest=t["views_digest"],
            changed=sum(m["replaced"]),
            centers=m["eligible"],
            tiles=sum(m["tiles"]),
            offline_s=t["offline_s"],
            fit_s=t["fit_s"],
            test_s=t["test_s"],
            **{k: val["scores"][k] for k in SCORES},
        )
        data.append(r)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "texture.csv", data)
    st.array_file(
        out / "texture.npz",
        cm=np.stack(cm),
        objects=np.stack(objects),
        tape=np.stack(tape),
        grad=np.stack(grad),
    )


def verify(out):
    spec = identify()["recipe"]
    rows = load_csv(out / "texture.csv")
    primary = {
        r["item"]: r for r in load_csv(out / "scores.csv") if r["mode"] == "same"
    }
    fits = {r["item"]: r for r in load_csv(out / "fits.csv")}
    assert len(rows) == len(CORES) * COUNT
    seen = set()
    result = []
    with np.load(out / "counts.npz", allow_pickle=False) as a:
        truth = a["sections"]
    with np.load(out / "texture.npz", allow_pickle=False) as a:
        cm, obj, tape, grad = (a[k] for k in ("cm", "objects", "tape", "grad"))
    assert cm.shape == (len(rows), 56, 8, 8) and obj.shape == (len(rows), 56, 5, 3)
    assert tape.shape == (len(rows), spec["readers"]["u"]["steps"], 8)
    assert grad.shape == (len(rows), len(SOURCES), 3)
    assert (grad[:, 1, 0] == grad[:, 2, 0]).all() and (grad[:, :, 0] > 0).all()
    assert (grad >= 0).all() and np.isfinite(grad).all()
    assert (grad[:, :, 0] >= grad[:, :, 1]).all() and (tape >= 0).all()
    for ii, row in enumerate(rows):
        block = int(row["block"])
        c = row["source"]
        e = cohort.episode(c, block, 4)
        assert c in CORES and 0 <= block < COUNT
        assert row["item"] == e.key + "/u/texture" and (c, block) not in seen
        seen.add((c, block))
        assert row["seen_oil_by_step_sha"] == expose(tape[ii])
        assert int(row["seed"]) == e.seed and int(row["changed"]) > 0
        approx = ref_scores(cm[ii], obj[ii])
        check_fields(row, {k: approx[k] for k in SCORES})
        measured = dict(source=c, block=block)
        for arm in ("layout", "graft"):
            k = e.key + "/u/" + arm
            rec = primary[k]
            assert all(row[key] == fits[k][key] for key in MATCH)
            start = int(rec["start"])
            a = truth[start : start + 56]
            np.testing.assert_array_equal(a[:, 0], cohort.scan_test(c))
            np.testing.assert_array_equal(
                a[:, 1:65].reshape(-1, 8, 8).sum(2), cm[ii].sum(2)
            )
            np.testing.assert_array_equal(
                a[:, 65:].reshape(-1, 5, 3)[:, :, 0], obj[ii, :, :, 0]
            )
            measured.update({arm + "_" + key: float(rec[key]) for key in SCORES})
        measured.update({"texture_" + key: approx[key] for key in SCORES})
        for j, source in enumerate(SOURCES):
            n, eq, value = grad[ii, j]
            measured[source + "_flat"] = 100 * eq / n
            measured[source + "_jump"] = value / n
        result.append(measured)
    assert len(seen) == COUNT * 3
    for c in [*CORES, "mean"]:
        chosen = [v for v in result if c == "mean" or v["source"] == c]
        keys = [
            "nearest_flat",
            "texture_flat",
            "measured_flat",
            "layout_oil5",
            "texture_oil5",
            "graft_oil5",
        ]
        print(c, *[key + " %.4f" % np.mean([v[key] for v in chosen]) for key in keys])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--tables", type=Path, default=BASE / "results")
    args = ap.parse_args()
    if args.runs:
        extract(args.runs, args.tables)
    verify(args.tables)
