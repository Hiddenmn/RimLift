"""Recount the inference-only controls using per-section counts and path histograms."""

from __future__ import annotations

import argparse
from pathlib import Path
from hashlib import sha256

import numpy as np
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

ARMS = ("dominant", "terminal", "local_q")
LINKS = MATCH + ("gen_digest", "rock", "unit")
FIELDS = ("first", "join", "kink")


LENGTHS = {"ddim01": 1, "ddim05": 5, "ddim10": 10, "ddim40": 40}


def plan(lengths=False):
    p = check_lock()
    file = "chain.json" if lengths else "intervene.json"
    spec = read(BASE / "robust" / file)
    assert hobj({k: v for k, v in spec.items() if k != "id"}) == spec["id"]
    assert p["id"] == spec["parent"] and spec["reference"] == "graft"
    for f, h in spec["sources"].items():
        assert (
            sha256(
                (BASE / "robust" / f).read_text(encoding="utf8").encode()
            ).hexdigest()
            == h
        )
    cfg = spec["recipe"]
    assert cfg["supply"] == p["recipe"]["supply"]
    assert cfg["readers"] == {"u": p["recipe"]["readers"]["u"]}
    assert len(cfg["groups"]) == 1
    group = cfg["groups"][0]
    assert group["arms"] == sorted(LENGTHS if lengths else ARMS)
    assert group["stop"] == 8 and group["n"] == [4]
    if lengths:
        assert spec["reverse"] == LENGTHS and cfg["supply"]["joint_reverse"] == 20
    return spec


def extract(root, out, lengths=False):
    if lengths:
        from chain import description, runner, st
    else:
        from intervene import description, runner, st

    spec = plan(lengths)
    name = "chain" if lengths else "interventions"
    assert spec == description() == read(root / "experiment.json")
    arrays = {k: [] for k in ("cm", "objects", "tape", "edge")}
    rows = []
    for job in runner.jobs(spec["recipe"]):
        path = root / "runs" / job["name"]
        assert runner.complete(path, job, spec["id"], True)
        rec = read(path / "result.json")
        _, t = training(rec)
        m = rec["supply"]["model"]
        assert t["arm"] == m["intervention"]
        assert m["path"] == ("last" if t["arm"] == "terminal" else "each")
        if lengths:
            assert m["calls"] == LENGTHS[t["arm"]]
            assert m["mask"] == "rim" and m["signal"] == "tube"
        c = job["episode"].core
        val = rec["measurements"][c]
        assert val["sections"] == [c + "/" + str(v) for v in cohort.scan_test(c)]
        with np.load(path / "counts.npz", allow_pickle=False) as f:
            assert np.isfinite(f["loss"]).all()
            for k, a in zip(
                arrays, (c + "_cm", c + "_objects", "exposure", "edge"), strict=True
            ):
                arrays[k].append(f[a])
        rows.append(
            dict(
                item=t["item"],
                arm=t["arm"],
                **{k: t[k] for k in LINKS if k != "seen_oil_by_step_sha"},
                seen_oil_by_step_sha=expose(arrays["tape"][-1]),
                reader_digest=t["reader_digest"],
                views_digest=t["views_digest"],
                **(
                    {k: m[k] for k in ("calls", "inputs_sha", "replay_sha")}
                    if lengths
                    else {
                        "rim_pixels": sum(m.get("rim_pixels", [])),
                        "mode": m.get("mode", 0),
                    }
                ),
                tube_max=t["tube_max"],
                offline_s=t["offline_s"],
                fit_s=t["fit_s"],
                test_s=t["test_s"],
                **{k: val["scores"][k] for k in SCORES},
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / (name + ".csv"), rows)
    st.array_file(out / (name + ".npz"), **{k: np.stack(v) for k, v in arrays.items()})


def distances(edge, ref):
    # Step 1, step 2 and second difference. Same path definition and CT grid
    # for the reference, unchanged baseline and interventions.
    a, b = edge.sum(axis=1), ref.sum(axis=1)
    assert a.shape == b.shape == (3, 257) and min(a.min(), b.min()) >= 0
    assert np.ptp(a.sum(-1)) == np.ptp(b.sum(-1)) == 0 and min(a.sum(), b.sum()) > 0
    u = a.cumsum(-1) / a.sum(-1, keepdims=True)
    v = b.cumsum(-1) / b.sum(-1, keepdims=True)
    return dict(zip(FIELDS, np.abs(u - v).sum(-1) / 32, strict=True))


def verify(out, lengths=False):
    spec = plan(lengths)
    arms = tuple(LENGTHS) if lengths else ARMS
    name = "chain" if lengths else "interventions"
    starts = {}
    source = load_csv(out / (name + ".csv"))
    fits = {r["item"]: r for r in load_csv(out / "fits.csv")}
    primary = {
        r["item"]: r for r in load_csv(out / "scores.csv") if r["mode"] == "same"
    }
    paths = {r["item"]: r for r in load_csv(out / "interfaces.csv")}
    groups = {}
    for r in [] if lengths else load_csv(out / "contours.csv"):
        if r["field"] == "layout":
            mode, total = groups.get(r["episode"], (int(r["mode"]), 0))
            assert mode == int(r["mode"])
            groups[r["episode"]] = (mode, total + int(r["changed"]))
    with np.load(out / "counts.npz", allow_pickle=False) as f:
        truth = f["sections"]
        base_edges = f["edge"]
    with np.load(out / "reference.npz", allow_pickle=False) as f:
        observed = f["edge"]
        lookup = {
            (s, *v): i
            for i, (s, v) in enumerate(zip(f["source"], f["scale"], strict=True))
        }
    with np.load(out / (name + ".npz"), allow_pickle=False) as f:
        cm, obj, tape, edge = (f[k] for k in ("cm", "objects", "tape", "edge"))
    n = len(source)
    assert (
        n == 24 * len(arms) and cm.shape == (n, 56, 8, 8) and obj.shape == (n, 56, 5, 3)
    )
    assert edge.shape == (n, 3, 5, 257) and tape.shape == (
        n,
        spec["recipe"]["readers"]["u"]["steps"],
        8,
    )
    assert all((a >= 0).all() for a in [cm, obj, tape, edge])
    assert (tape.sum(-1) == 6 * 160**2).all()
    data = {}
    for i, r in enumerate(source):
        c, b, a = r["source"], int(r["block"]), r["arm"]
        assert c in CORES and 0 <= b < 8 and a in arms
        e = cohort.episode(c, b, 4)
        j = e.key + "/u/graft"
        assert r["item"] == e.key + "/u/" + a and int(r["seed"]) == e.seed
        for k in LINKS:
            assert r[k] == fits[j][k], (j, a, k, r[k], fits[j][k])
        assert (
            float(r["tube_max"]) < 2.0e-5
            and expose(tape[i]) == r["seen_oil_by_step_sha"]
        )
        if lengths:
            # Replay must match every CT and label map in the original bank.
            assert r["replay_sha"] == fits[j]["views_digest"]
            assert int(r["calls"]) == LENGTHS[a]
            assert len(bytes.fromhex(r["inputs_sha"])) == 32
            assert starts.setdefault(j, r["inputs_sha"]) == r["inputs_sha"]
            assert r["views_digest"] != r["replay_sha"]
        elif a == "dominant":
            mode, changed = groups[e.key]
            assert int(r["mode"]) == mode
            assert (changed + 3) // 4 <= int(r["rim_pixels"]) <= changed
            assert (r["views_digest"] == fits[j]["views_digest"]) == (changed == 0)
            if changed == 0:
                assert r["reader_digest"] == fits[j]["reader_digest"]
                check_fields(r, {k: float(primary[j][k]) for k in SCORES})
        else:
            assert int(r["mode"]) == int(r["rim_pixels"]) == 0
        off = int(primary[j]["start"])
        part = truth[off : off + 56]
        np.testing.assert_array_equal(part[:, 0], cohort.scan_test(c))
        np.testing.assert_array_equal(
            part[:, 1:65].reshape(56, 8, 8).sum(2), cm[i].sum(2)
        )
        np.testing.assert_array_equal(part[:, 65::3], obj[i, :, :, 0])
        z = ref_scores(cm[i], obj[i])
        check_fields(r, {k: z[k] for k in SCORES})
        h = int(fits[j]["hist_index"])
        original = base_edges[h]
        idx = lookup[c, float(r["rock"]), float(r["unit"])]
        np.testing.assert_array_equal(edge[i].sum(-1), original.sum(-1))
        ref = observed[idx]
        check_fields(paths[j], distances(original, ref))
        q = data.setdefault(
            (c, b),
            dict(
                source=c,
                block=b,
                graft={
                    **{k: float(primary[j][k]) for k in SCORES},
                    **distances(original, ref),
                },
            ),
        )
        assert a not in q
        q[a] = {**{k: z[k] for k in SCORES}, **distances(edge[i], ref)}
    result = [data[c, b] for c in CORES for b in range(8)]
    if lengths:
        assert len(starts) == len(set(starts.values())) == 24
        for obs in result:
            assert all(k in obs for k in arms)
    for method in ["graft", *arms]:
        y = [r[method]["oil5"] for r in result]
        print(
            method,
            f"mIoU {np.mean(y):.3f}, first and second step",
            *(f"{np.mean([r[method][k] for r in result]):.5f}" for k in FIELDS[:2]),
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path)
    ap.add_argument(
        "--lengths", action="store_true", help="recount sampling steps instead"
    )
    ap.add_argument("--tables", type=Path, default=BASE / "results")
    args = ap.parse_args()
    if args.runs:
        extract(args.runs, args.tables, args.lengths)
    verify(args.tables, args.lengths)
