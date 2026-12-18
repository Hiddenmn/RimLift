"""Validate per-fit outputs and build a compact, reader-independent result bundle.

The CSV reports percentages, not fractions. Counts are native-grid integers,
pooled before taking ratios. Pass --partial only to inspect a running study.
No scans, private paths, model files or source images are exported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import cohort
from diagnosis import disagreement

TYPES = ("film", "corner", "droplet", "column", "cluster")
LABELS = ("exterior", "rock", "water", *TYPES)
ARRAYS = ("gray", "edge", "faces", "ray", "spatial")
VECTORS = {"iou": LABELS, "f1": TYPES, "measured": TYPES, "estimated": TYPES}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def canon(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def hobj(obj):
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def check_close(x, y, key=""):
    a = np.asarray(x, np.float64)
    b = np.asarray(y, np.float64)
    if a.shape != b.shape or not np.allclose(
        a, b, rtol=1e-11, atol=1e-11, equal_nan=True
    ):
        raise ValueError((key, x, y))


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows for " + str(path))
    keys = dict.fromkeys(k for r in rows for k in r)
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keys), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ref_scores(pixel, objects):
    # Separate implementation, using scalar ratios for each annotated class.
    a = pixel.astype("i8").sum(0)
    o = objects.astype("i8").sum(0)
    if (a < 0).any() or (o < 0).any():
        raise ValueError("negative counts")
    if not (o[:, 2, None] <= o[:, :2]).all():
        raise ValueError("unpaired object")
    iou = []
    for k in range(8):
        tp = int(a[k, k])
        union = int(a[:, k].sum() + a[k].sum()) - tp
        iou.append(100 * tp / union if a[k].sum() > 0 else None)
    obj = [200 * int(v) / (int(g) + int(p)) if g > 0 else None for g, p, v in o]
    gt = a.sum(1)[3:]
    pr = a.sum(0)[3:]
    t = int(gt.sum())
    d = int(pr.sum())
    hit = int(a[3:, 3:].sum())
    if t == 0:
        raise ValueError("no oil in the reference scan")
    if (o[:, 0] > gt).any() or (o[:, 1] > pr).any():
        raise ValueError("object count exceeds area")
    ref = gt * 100.0 / t
    est = pr * 100.0 / max(1, d)

    def mean(v):
        return float(np.mean([k for k in v if k is not None]))

    return dict(
        oil5=mean(iou[3:]),
        all8=mean(iou),
        oil=100 * hit / (t + d - hit),
        type_accuracy=100 * int(a[3:, 3:].trace()) / max(1, hit),
        oil_bias=100 * (d - t) / t,
        profile_tv=np.abs(est - ref).sum() / 2 if d else 100.0,
        area_pp=100 * (d - t) / a.sum(),
        fluid_pp=100 * (d / max(1, a[:, 2:].sum()) - t / a[2:, :].sum()),
        f1_macro=mean(obj),
        iou=iou,
        f1=obj,
        measured=ref,
        estimated=est,
    )


def flatten(scores):
    r = {}
    for k, v in scores.items():
        if k not in VECTORS:
            r[k] = v
        else:
            r.update({k + "_" + s: a for s, a in zip(VECTORS[k], v, strict=True)})
    for k in ("area_pp", "fluid_pp", "oil_bias"):
        r["abs_" + k] = abs(scores[k])
    return r


def training(rec):
    j = rec["job"]
    e = j["episode"]
    sup = rec["supply"]
    m = sup["model"]
    steps = j["config"]["steps"]
    z = dict(
        item=j["key"],
        tag=j["group"],
        block=e["draw"],
        source=e["core"],
        n=len(e["support"]),
        seed=e["seed"],
        reader=j["reader"],
        steps=steps,
        arm=j["method"],
    )
    if len(rec["training"]) != z["n"] or set(rec["training"]) != {
        e["core"] + "/" + str(i) for i in e["support"]
    }:
        raise ValueError("support does not match the plan")
    t = dict(
        **z,
        fit_s=rec["fit_s"],
        test_s=rec["score_s"],
        total_s=rec["total_s"],
        offline_s=sup["offline_s"],
        cold_fit_s=sup["cold_fit_s"],
        view_s=sup["view_s"],
        oil_geometry=sup.get("oil_geometry"),
        offline_peak=sup["peak_mb"],
        train_peak=rec["peak_mb"],
        params=rec["nparams"],
        n_aux=sup.get("size", 0),
        training_digest=hobj(rec["training"]),
        reader_digest=rec["model"],
        placement=m.get("placement_id"),
        views_digest=hobj(sup["hashes"]) if sup.get("hashes") else None,
        **rec["scale"],
    )
    raw = np.asarray(rec["pixels"], "i8")
    t.update({"support_" + k: v for k, v in zip(LABELS, raw.sum(0))})
    if t["n_aux"]:
        counts = np.array(sup["pixels"], np.int64)
        if (
            counts.shape != (t["n_aux"], 8)
            or not (counts.sum(1) == np.prod(cohort.DOMAIN[e["core"]])).all()
        ):
            raise ValueError("auxiliary size")
        t.update({"aux_" + k: v for k, v in zip(LABELS, counts.sum(0))})
        t["oil_counts_digest"] = hobj(counts[:, 3:].tolist())
        t["per_image_oil"] = float(counts[:, 3:].sum() / len(counts))
        t["oil_factor"] = t["per_image_oil"] / (raw[:, 3:].sum() / len(raw))
    if "counts" in m and "placement_id" in m:
        t.update(
            eligible=m["size"],
            placements=sum(m["counts"]),
            load=m.get("load"),
            beta=m.get("power"),
        )
    if "generator" in m:
        g = m["generator"]
        t.update(
            gen_params=g["params"],
            gen_steps=g["steps"],
            gen_s=g["fit_s"],
            gen_digest=g["weights"],
        )
    if "painter" in m:
        t.update(paint_params=m["painter"]["params"], paint_s=m["painter"]["fit_s"])
    if "tube_info" in m:
        u = m["tube_info"]
        n = sum(v["tubes"] for v in u)
        t.update(
            tubes=n,
            tubes_merged=sum(v["merged"] for v in u),
            components=sum(v["components"] for v in u),
            tube_pixels=sum(v["area"] for v in u),
            tube_max=max(v["peak"] for v in u),
            tube_mae=sum(v["mae"] * v["tubes"] for v in u) / n,
            oil_pixel_mae=np.mean([v["pixel_mae"] for v in u]),
        )
        if "far" in u[0]:
            t["host_share"] = sum(v["far"] for v in u) / counts.sum()
            t["editable_share"] = sum(v["editable"] for v in u) / counts.sum()
        if (
            m["radius"] == 2
            and m["signal"] != "free"
            and m["rule"].removesuffix("end")
            in ("terminal", "path", "hard", "orth", "clamp", "residual", "local")
        ):
            if t["tube_max"] >= 2e-5:
                raise ValueError("tube mean")
    return z, t


def load_all(folder, partial=False, check=True, *, complete_draws=False):
    folder = Path(folder)
    h = read(folder / "experiment.json")
    r = h["recipe"]
    final = h["final"]
    if final != (r["use"] == "study"):
        raise ValueError("experiment type mismatch")
    expected = {}
    for group in r["groups"]:
        for block in range(group.get("start", 0), group["stop"]):
            for n in group["n"]:
                for c in group.get("cores", cohort.CORES):
                    e = cohort.episode(c, block if final else block + 10000, n)
                    tests = [c]
                    if block < group.get("stage", 0):
                        tests += cohort.TRANSFER[c]
                    if group.get("cross"):
                        tests += [v for v in cohort.CORES if v != c]
                    for reader in group["readers"]:
                        for arm in group["arms"]:
                            key = "/".join((e.key, reader, arm))
                            if key in expected:
                                raise ValueError(key)
                            expected[key] = (e, group["tag"], reader, arm, tests)
    paths = {
        p.parent.relative_to(folder / "runs").as_posix(): p
        for p in (folder / "runs").glob("*/*/*/result.json")
    }
    if not partial and paths.keys() != expected.keys():
        raise ValueError(
            (
                "coverage",
                list(expected.keys() - paths.keys())[:3],
                list(paths.keys() - expected.keys())[:3],
            )
        )
    if not paths.keys() <= expected.keys():
        raise ValueError("unplanned comparison")
    if complete_draws:
        if not partial:
            raise ValueError("complete-draw filtering is only for previews")
        # While workers are running, some two-arm contrasts finish before
        # the associated multi-arm figures. Use a shared draw set for both.
        unfinished = {expected[k][0].draw for k in expected.keys() - paths.keys()}
        before = len(paths)
        paths = {k: p for k, p in paths.items() if expected[k][0].draw not in unfinished}
        print("Preview only: holding out", before - len(paths), "fits in unfinished draws.")
    if not paths:
        raise ValueError("no completed fits for the requested analysis")
    refs = {}
    fits = []
    outcomes = []
    counts = []
    hist = []
    zones = []
    identical = {}

    def same(tag, value):
        if identical.setdefault(tag, value) != value:
            raise ValueError(("inconsistent", tag))

    for k in sorted(paths):
        path = paths[k]
        rec = read(path)
        job = rec["job"]
        e, tag, reader, arm, scans = expected[k]
        if rec["lock"] != h["lock"] or job["key"] != k:
            raise ValueError(k)
        if canon(job["episode"]) != canon(e.properties()):
            raise ValueError("episode")
        if (tag, reader, arm, scans) != (
            job["group"],
            job["reader"],
            job["method"],
            job["scans"],
        ):
            raise ValueError(k)
        if not set(rec["measurements"]) == set(scans):
            raise ValueError(k)
        z, t = training(rec)
        same((reader, "architecture"), (t["params"], canon(job["config"])))
        same((e.key, "training"), (t["training_digest"], canon(rec["scale"])))
        if t.get("placement"):
            same(
                (e.key, t["load"], t["beta"], "placement"),
                (t["placement"], t["oil_counts_digest"], t["oil_geometry"]),
            )
        if t.get("views_digest"):
            same((e.key, arm, "views"), t["views_digest"])
        file = path.parent / "counts.npz"
        if (
            check
            and hashlib.sha256(file.read_bytes()).hexdigest() != rec["files"][file.name]
        ):
            raise ValueError("unverified counts " + k)
        with np.load(file, allow_pickle=False) as f:
            exposure = f["exposure"]
            conf = job["config"]
            if exposure.shape != (conf["steps"], 8) or not np.all(
                exposure.sum(1) == conf["batch"] * conf["patch"] ** 2
            ):
                raise ValueError("training exposure " + k)
            t.update({"seen_" + k: int(v) for k, v in zip(LABELS, exposure.sum(0))})
            t["seen_oil_by_step_sha"] = hashlib.sha256(
                exposure[:, 3:].astype("<i4").tobytes()
            ).hexdigest()
            if t.get("placement"):
                same(
                    (e.key, reader, t["load"], t["beta"], "oil exposure"),
                    t["seen_oil_by_step_sha"],
                )
            if not np.isfinite(f["loss"]).all():
                raise ValueError(k)
            if "edge" in f:
                t["hist_index"] = len(hist)
                hist.append({a: f[a] for a in ARRAYS})
                if t["n_aux"]:
                    check_close(f["gray"].sum(-1), [t["aux_" + l] for l in LABELS], k)
            for c in scans:
                info = rec["measurements"][c]
                ref = refs.setdefault(c, read(folder / "references" / (c + ".json")))
                slices = cohort.scan_test(c) if final else cohort.PILOT[c]
                if hobj(ref) != info["reference"] or info["sections"] != [
                    c + "/" + str(i) for i in slices
                ]:
                    raise ValueError("evaluation mismatch " + k)
                if set(ref.values()) & set(rec["training"].values()):
                    raise ValueError("shared pixels " + k)
                a, b = f[c + "_cm"], f[c + "_objects"]
                if a.shape != (len(slices), 8, 8) or b.shape != (len(slices), 5, 3):
                    raise ValueError("incomplete " + k)
                if not (a.sum((1, 2)) == np.prod(cohort.DOMAIN[cohort.SCANS[c]])).all():
                    raise ValueError("area")
                same((c, "reference"), (a.sum(2).tobytes(), b[:, :, 0].tobytes()))
                zone = f[c + "_zones"]
                if not np.array_equal(zone.sum(0), a.sum(0)):
                    raise ValueError("distance strata disagree with pooled counts")
                same((c, "distances"), zone.sum(2).tobytes())
                zones.append(zone)
                vals = ref_scores(a, b)
                if set(vals) != set(info["scores"]):
                    raise ValueError("unregistered score")
                for label, num in vals.items():
                    check_close(num, info["scores"][label], k + ":" + label)
                outcomes.append(
                    dict(
                        **z,
                        scan=c,
                        mode="same"
                        if c == e.core
                        else "stage"
                        if cohort.SCANS[c] == e.core
                        else "other",
                        start=len(counts),
                        planes=len(a),
                        **flatten(vals),
                        **disagreement(zone),
                    )
                )
                counts.extend(
                    np.column_stack(
                        [slices, a.reshape(len(a), 64), b.reshape(len(a), 15)]
                    )
                )
        fits.append(t)
    print(
        len(fits),
        "of",
        len(expected),
        "fits;",
        len(outcomes),
        "evaluations;",
        len(counts),
        "section predictions",
    )
    return h, fits, outcomes, np.asarray(counts, dtype=np.int32), hist, np.stack(zones)


def export(root, out, partial=False, *, complete_draws=False):
    h, fits, rows, counts, hist, zones = load_all(root, partial, complete_draws=complete_draws)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "fits.csv", fits)
    write_csv(out / "scores.csv", rows)
    np.savez_compressed(
        out / "counts.npz",
        sections=counts,
        zones=zones,
        **{a: np.stack([i[a] for i in hist]) for a in ARRAYS if hist},
    )
    (out / "run.json").write_text(
        canon(dict(**h, partial=partial)) + "\n", encoding="utf8"
    )
    print("Result files:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--complete-draws",
        action="store_true",
        help="with --partial, preview only draws for which all planned fits have finished",
    )
    opt = p.parse_args()
    if opt.complete_draws and not opt.partial:
        p.error("--complete-draws requires --partial")
    export(opt.runs, opt.out, opt.partial, complete_draws=opt.complete_draws)
