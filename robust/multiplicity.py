"""Compare a second diffusion draw with a second oil layout.

Extract counts with --runs REPEATS --main ORIGINAL. Without those switches,
check all predictions, memberships and paired identities from release files.
Only the extraction step needs torch or the original training runs.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np

from collect import BASE, CORES, MATCH, SCORES, training, expose, cohort
from collect import (
    load_csv,
    check_lock,
    check_fields,
    read,
    hobj,
    ref_scores,
    write_csv,
)

ARMS = {
    ("layout", "one"): "copy4",
    ("graft", "one"): "draw4",
    ("graft", "two"): "twice",
}
DISPLAY_ORDER = ("copy4", "draw4", "twice", "copy8", "draw8")
AGREE = (
    "training_digest",
    "params",
    "n_aux",
    "seed",
    "source",
    "block",
    "steps",
    "gen_digest",
)


def plan():
    d = read(BASE / "robust" / "repeat.json")
    assert hobj({k: v for k, v in d.items() if k != "id"}) == d["id"]
    p = check_lock()
    assert d["parent"] == p["id"]
    assert d["order"] == list(range(4)) * 2
    assert all(
        v == p["recipe"]["readers"]["u"] for v in d["recipe"]["readers"].values()
    )
    assert [v["stop"] for v in d["recipe"]["groups"]] == [8, 8]
    for f, h in d["sources"].items():
        assert (
            sha256(
                (BASE / "robust" / f).read_text(encoding="utf8").encode()
            ).hexdigest()
            == h
        )
    return d


def extract(runs, main, out):
    from repeat import description, runner

    cfg = plan()
    assert cfg == description() == read(runs / "experiment.json")
    cm, obj, counts, pairs, rows = [], [], [], [], []
    for job in runner.jobs(cfg["recipe"]):
        folder = runs / "runs" / job["name"]
        assert runner.complete(folder, job, cfg["id"], True)
        rec = read(folder / "result.json")
        e = job["episode"]
        name = e.core
        val = rec["measurements"][name]
        assert val["sections"] == [name + "/" + str(v) for v in cohort.scan_test(name)]
        own = rec["supply"]["hashes"]
        older = read(main / "runs" / e.key / "u" / job["method"] / "result.json")
        assert older["lock"] == cfg["parent"]
        old = older["supply"]["hashes"]
        assert len(own) == len(old) == 8 and own[:4] == old[:4]
        _, t = training(rec)
        with np.load(folder / "counts.npz", allow_pickle=False) as z:
            assert np.isfinite(z["loss"]).all()
            cm.append(z[name + "_cm"])
            obj.append(z[name + "_objects"])
            counts.append(z["exposure"])
        pairs.append([own, old])
        rows.append(
            dict(
                item=t["item"],
                arm=t["arm"],
                **{k: t[k] for k in MATCH if k != "seen_oil_by_step_sha"},
                seen_oil_by_step_sha=expose(counts[-1]),
                reader_digest=t["reader_digest"],
                views_digest=t["views_digest"],
                gen_digest=t.get("gen_digest", ""),
                offline_s=t["offline_s"],
                fit_s=t["fit_s"],
                test_s=t["test_s"],
                **{k: val["scores"][k] for k in SCORES},
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "repeat.csv", rows)
    np.savez_compressed(
        out / "repeat.npz",
        cm=np.stack(cm),
        objects=np.stack(obj),
        tape=np.stack(counts),
        hashes=np.asarray(pairs, dtype="S64"),
    )


def verify(out):
    cfg = plan()
    data = load_csv(out / "repeat.csv")
    fits = {r["item"]: r for r in load_csv(out / "fits.csv")}
    scores = {r["item"]: r for r in load_csv(out / "scores.csv") if r["mode"] == "same"}
    with np.load(out / "counts.npz", allow_pickle=False) as f:
        truth = f["sections"]
    with np.load(out / "repeat.npz", allow_pickle=False) as f:
        cm, obj, obs, hashes = (f[k] for k in ("cm", "objects", "tape", "hashes"))
    n = len(data)
    assert n == 72 and hashes.shape == (n, 2, 8)
    assert cm.shape == (n, 56, 8, 8) and obj.shape == (n, 56, 5, 3)
    assert obs.shape == (n, cfg["recipe"]["readers"]["one"]["steps"], 8)
    assert (cm >= 0).all() and (obj >= 0).all() and (obs >= 0).all()
    assert (obs.sum(-1) == 6 * 160**2).all()
    paired = {}
    for i, r in enumerate(data):
        c, b = r["source"], int(r["block"])
        assert c in CORES and 0 <= b < 8
        ep = cohort.episode(c, b, 4)
        a, u = r["arm"], r["reader"]
        v = ARMS[a, u]
        j = ep.key + "/u/" + a
        assert r["item"] == ep.key + "/" + u + "/" + a and int(r["seed"]) == ep.seed
        assert all(r[k] == fits[j][k] for k in AGREE)
        assert expose(obs[i]) == r["seen_oil_by_step_sha"]
        new, old = hashes[i].astype(str).tolist()
        assert hobj(old) == fits[j]["views_digest"] and hobj(new) == r["views_digest"]
        assert new[:4] == old[:4] and len(set(old)) == 8
        if u == "one":
            assert new[4:] == new[:4]
        else:
            assert len(set(new + old)) == 12
        pos = int(scores[j]["start"])
        part = truth[pos : pos + 56]
        np.testing.assert_array_equal(part[:, 0], cohort.scan_test(c))
        np.testing.assert_array_equal(
            part[:, 1:65].reshape(-1, 8, 8).sum(2), cm[i].sum(2)
        )
        np.testing.assert_array_equal(part[:, 65::3], obj[i, :, :, 0])
        z = ref_scores(cm[i], obj[i])
        check_fields(r, {k: z[k] for k in SCORES})
        assert (c, b, v) not in paired
        paired[c, b, v] = i
    result = []
    for c in CORES:
        for b in range(8):
            ep = cohort.episode(c, b, 4)
            d = dict(source=c, block=b)
            base = paired[c, b, "copy4"]
            for v in ARMS.values():
                i = paired[c, b, v]
                assert all(data[base][k] == data[i][k] for k in MATCH if k != "reader")
                np.testing.assert_array_equal(obs[i, :, 3:], obs[base, :, 3:])
                d.update({v + "_" + k: float(data[i][k]) for k in SCORES})
            for a, field in [("layout", "copy8"), ("graft", "draw8")]:
                j = ep.key + "/u/" + a
                d.update({field + "_" + k: float(scores[j][k]) for k in SCORES})
            result.append(d)
        print(
            c,
            "mean oil-type mIoU",
            *(
                f"{v}: {np.mean([r[v + '_oil5'] for r in result if r['source'] == c]):.3f}"
                for v in DISPLAY_ORDER
            ),
        )
    for first, second in (
        ("draw4", "copy4"),
        ("twice", "draw4"),
        ("draw8", "twice"),
        ("draw8", "copy8"),
    ):
        diffs = [r[first + "_oil5"] - r[second + "_oil5"] for r in result]
        print(first, "minus", second, f"{np.mean(diffs):+.4f} points (matched mean)")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--main", type=Path)
    ap.add_argument("--tables", type=Path, default=BASE / "results")
    a = ap.parse_args()
    if bool(a.runs) != bool(a.main):
        ap.error("supply both --runs and --main to extract results")
    if a.runs:
        extract(a.runs, a.main, a.tables)
    verify(a.tables)
