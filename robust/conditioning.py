"""Two conditioning factors on 44 supports per specimen, paired with the main bank.

All rows refer to the fixed test stacks. The 11 cell is the original
RimLift fit. Do not combine this extra study with the first 16 draws or
modify any of the primary comparisons.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.stats import t
from collect import (
    BASE,
    CORES,
    MATCH,
    SCORES,
    training,
    expose,
    cohort,
    load_csv,
    check_lock,
    check_fields,
    read,
    hobj,
    ref_scores,
    write_csv,
)

CELLS = ("graft_oil_free", "graft_free", "graft_oil", "graft")
EFFECTS = ("both_vs_neither", "rim_given_levels", "levels_given_rim", "interaction")
MEASURES = ("faces_tv", "gray")
MATCHED = (*MATCH, "rock", "unit")


def plan():
    cfg = check_lock()
    spec = read(BASE / "robust" / "factor.json")
    assert hobj({k: v for k, v in spec.items() if k != "id"}) == spec["id"]
    assert spec["parent"] == cfg["id"] and spec["reference"] == CELLS[-1]
    assert spec["columns"] == list(CELLS)
    assert [spec["cells"][a] for a in CELLS] == [[0, 0], [1, 0], [0, 1], [1, 1]]
    assert spec["sources"] == {
        "factor.py": sha256(
            (BASE / "robust" / "factor.py").read_text(encoding="utf8").encode()
        ).hexdigest()
    }
    r = spec["recipe"]
    assert r["supply"] == cfg["recipe"]["supply"]
    assert r["readers"] == {"u": cfg["recipe"]["readers"]["u"]}
    (g,) = r["groups"]
    assert g["arms"] == list(CELLS[:-1]) and g["n"] == [4]
    assert (g["start"], g["stop"]) == (16, 60)
    return spec


def extract(root, out):
    from factor import runner, description, st

    spec = plan()
    assert spec == description() == read(root / "experiment.json")
    arr = {k: [] for k in ("cm", "objects", "tape", "faces", "gray")}
    rows = []
    for job in runner.jobs(spec["recipe"]):
        source = root / "runs" / job["name"]
        assert runner.complete(source, job, spec["id"], True)
        rec = read(source / "result.json")
        _, train = training(rec)
        model = rec["supply"]["model"]
        c = job["episode"].core
        assert model["path"] == "each"
        rim, level = spec["cells"][job["method"]]
        assert model["mask"] == ("rim" if rim else "oil")
        assert model["signal"] == ("tube" if level else "free")
        assert train["n_aux"] == 8 and train["gen_steps"] == 1500
        answer = rec["measurements"][c]
        assert answer["sections"] == [f"{c}/{v}" for v in cohort.scan_test(c)]
        with np.load(source / "counts.npz", allow_pickle=False) as arrays:
            assert np.isfinite(arrays["loss"]).all()
            names = (c + "_cm", c + "_objects", "exposure", "faces", "gray")
            for k, key in zip(arr, names, strict=True):
                arr[k].append(arrays[key])
        rows.append(
            dict(
                item=train["item"],
                arm=train["arm"],
                rim=rim,
                level=level,
                **{k: train[k] for k in MATCHED if k != "seen_oil_by_step_sha"},
                seen_oil_by_step_sha=expose(arr["tape"][-1]),
                **{
                    k: train[k]
                    for k in (
                        "gen_digest",
                        "views_digest",
                        "reader_digest",
                        "tube_max",
                        "tube_mae",
                        "gen_s",
                        "offline_s",
                        "fit_s",
                        "test_s",
                    )
                },
                **{k: answer["scores"][k] for k in SCORES},
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "factor.csv", rows)
    st.array_file(out / "factor.npz", **{k: np.stack(v) for k, v in arr.items()})


def quality(faces, gray, ref_faces, ref_gray):
    def proportions(x):
        return x / x.sum(-1, keepdims=True)

    u = proportions(faces.sum(0).ravel())
    v = proportions(ref_faces.sum(0).ravel())
    use = (gray[3:].sum(-1) > 0) & (ref_gray[3:].sum(-1) > 0)
    assert use.any()
    a = proportions(gray[3:][use])
    b = proportions(ref_gray[3:][use])
    return dict(
        faces_tv=50 * float(np.abs(u - v).sum()),
        gray=float(np.abs((a - b).cumsum(-1)).sum(-1).mean() / 32),
    )


def verify(out):
    spec = plan()
    raw = load_csv(out / "factor.csv")
    fits = {r["item"]: r for r in load_csv(out / "fits.csv")}
    main = {r["item"]: r for r in load_csv(out / "scores.csv") if r["mode"] == "same"}
    im = {r["item"]: r for r in load_csv(out / "interfaces.csv")}
    with np.load(out / "counts.npz", allow_pickle=False) as f:
        truth, faces, gray = (f[k] for k in ("sections", "faces", "gray"))
    with np.load(out / "reference.npz", allow_pickle=False) as f:
        ref_faces, ref_gray = f["faces"], f["gray"]
        lookup = {
            (c, *x): i
            for i, (c, x) in enumerate(zip(f["source"], f["scale"], strict=True))
        }
    with np.load(out / "factor.npz", allow_pickle=False) as f:
        cm, objs, tape, ft, gt = (
            f[k] for k in ("cm", "objects", "tape", "faces", "gray")
        )
    n = len(raw)
    assert n == len({q["item"] for q in raw}) == 396
    assert cm.shape == (n, 56, 8, 8) and objs.shape == (n, 56, 5, 3)
    assert (
        tape.shape == (n, 900, 8)
        and ft.shape == (n, 5, 2, 3)
        and gt.shape == (n, 8, 257)
    )
    assert all(v.min() >= 0 for v in (cm, objs, tape, ft, gt))
    assert (tape.sum(-1) == 6 * 160**2).all()
    data = {}
    seen = {}
    for i, r in enumerate(raw):
        c, b, a = r["source"], int(r["block"]), r["arm"]
        assert 16 <= b < 60 and c in CORES and a in CELLS[:-1]
        e = cohort.episode(c, b, 4)
        link = e.key + "/u/graft"
        assert r["item"] == e.key + "/u/" + a and int(r["seed"]) == e.seed
        assert [int(r["rim"]), int(r["level"])] == spec["cells"][a]
        if int(r["level"]):
            assert float(r["tube_max"]) < 2e-5
        for k in MATCHED:
            assert r[k] == fits[link][k], (link, a, k)
        assert expose(tape[i]) == r["seen_oil_by_step_sha"]
        z = ref_scores(cm[i], objs[i])
        y = {k: z[k] for k in SCORES}
        check_fields(r, y)
        start = int(main[link]["start"])
        obs = truth[start : start + 56]
        np.testing.assert_array_equal(obs[:, 0], cohort.scan_test(c))
        np.testing.assert_array_equal(
            obs[:, 1:65].reshape(-1, 8, 8).sum(2), cm[i].sum(2)
        )
        np.testing.assert_array_equal(obs[:, 65::3], objs[i, :, :, 0])
        h = int(fits[link]["hist_index"])
        j = lookup[c, float(r["rock"]), float(r["unit"])]
        assert j == int(im[link]["reference_index"])
        np.testing.assert_array_equal(gray[h, 3:].sum(1), gt[i, 3:].sum(1))
        np.testing.assert_array_equal(faces[h].sum((1, 2)), ft[i].sum((1, 2)))
        if int(r["rim"]):
            np.testing.assert_array_equal(faces[h].sum(-1), ft[i].sum(-1))
        check_fields(im[link], quality(faces[h], gray[h], ref_faces[j], ref_gray[j]))
        y.update(quality(ft[i], gt[i], ref_faces[j], ref_gray[j]))
        item = data.setdefault(
            (b, c),
            dict(
                graft={
                    **{k: float(main[link][k]) for k in SCORES},
                    **{k: float(im[link][k]) for k in MEASURES},
                }
            ),
        )
        assert a not in item
        item[a] = y
        seen.setdefault((b, c), {fits[link]["views_digest"]}).add(r["views_digest"])
    assert len(data) == 132 and all(len(v) == 4 for v in seen.values())
    cube = {}
    for k in (*SCORES, *MEASURES):
        cube[k] = np.array(
            [[[data[b, c][a][k] for a in CELLS] for c in CORES] for b in range(16, 60)]
        )
        assert cube[k].shape == (44, 3, 4) and np.isfinite(cube[k]).all()
    return cube


def contrasts(cube):
    specs = plan()["comparisons"]
    assert set(specs) == set(EFFECTS)
    table = cube["oil5"]
    crit = t.ppf(1 - 0.05 / (2 * len(EFFECTS)), 43)
    results = {}
    for name in EFFECTS:
        w = np.asarray(specs[name])
        assert w.shape == (4,) and w.sum() == 0
        delta = table @ w
        paired = delta.mean(axis=1)
        radius = crit * paired.std(ddof=1) / np.sqrt(44)
        center = paired.mean()
        results[name] = dict(
            per_rock=delta.mean(axis=0),
            mean=center,
            lo=center - radius,
            hi=center + radius,
            wins=int((paired > 0).sum()),
        )
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--tables", type=Path, default=BASE / "results")
    a = ap.parse_args()
    if a.runs:
        extract(a.runs, a.tables)
    cube = verify(a.tables)
    print("In order", *CELLS)
    for k, c in cube.items():
        print(k, *np.round(c.mean((0, 1)), 4))
    for k, c in contrasts(cube).items():
        print(
            k,
            "mean and simultaneous interval",
            *(round(c[j], 4) for j in ("mean", "lo", "hi")),
        )
