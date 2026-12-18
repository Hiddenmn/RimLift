"""RimLift | from per-section counts to the paper.

With no arguments, print and check the main comparisons (NumPy + SciPy).
With --full NEW_FOLDER, also recalculate the secondary comparisons,
all editable table rows and the three statistical graphics in that folder.
No raw data, weights, device access or internet connection is used.
"""

from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
import cohort
import inference_stats

METHODS = {
    "d4": "Measured",
    "fixed": "Fixed mask",
    "layout": "Copy",
    "wide": "Wide copy",
    "redraw": "Redraw",
    "graft": "RimLift",
}
RESULTS = ROOT / "results"


def readcsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def controls(recipe):
    (family,) = [c for c in recipe["families"] if c["name"] == "typing"]
    assert family["method"] == recipe["main"]["method"]
    assert family["metric"] == recipe["main"]["target"]
    return family["contrasts"]


def recount(src, run):
    """An independent, short path from native counts to the primary endpoint."""
    cfg = run["recipe"]["main"]
    arms = [*controls(run["recipe"]), cfg["method"]]
    if set(arms) != set(METHODS) or cfg["target"] != "oil5":
        raise ValueError("incompatible endpoints")
    stats = {k: np.full((cfg["blocks"], 3), np.nan) for k in arms}
    expected = {}
    with np.load(src / "counts.npz", allow_pickle=False) as z:
        matrix = z["sections"]
    for r in readcsv(src / "scores.csv"):
        a = r["arm"]
        if not (
            r["mode"] == "same"
            and r["reader"] == cfg["reader"]
            and a in arms
            and int(r["n"]) == cfg["labels"]
        ):
            continue
        c = r["source"]
        n = int(r["block"])
        i = cohort.CORES.index(c)
        ep = cohort.episode(c, n, 4)
        assert r["item"] == f"{ep.key}/u/{a}" and int(r["seed"]) == ep.seed
        assert r["scan"] == c and int(r["planes"]) == 56
        if not np.isnan(stats[a][n, i]):
            raise ValueError(f"duplicate {r['item']}")
        j = int(r["start"])
        m = matrix[j : j + 56]
        np.testing.assert_array_equal(m[:, 0], cohort.scan_test(c))
        cm = m[:, 1:65].reshape(56, 8, 8).astype(np.int64)
        truth = cm.sum(axis=2)
        assert np.all(truth.sum(1) == math.prod(cohort.DOMAIN[c]))
        assert cm.min() >= 0
        np.testing.assert_array_equal(truth, expected.setdefault(c, truth))
        pooled = cm.sum(0)
        assert np.all(pooled.sum(1)[3:] > 0)
        tp = pooled.diagonal()
        union = pooled.sum(0) + pooled.sum(1) - tp
        stats[a][n, i] = 100 * np.mean(tp[3:] / union[3:])
        if abs(stats[a][n, i] - float(r["oil5"])) > 1e-10:
            raise ValueError(f"score mismatch: {r['item']}")
    for arm, arr in stats.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"not all {arr.size} scores available for {arm}")
    return stats


def primary(src):
    run = load(src / "run.json")
    plan = load(ROOT / "code" / "lock.json")
    if (
        not run["final"]
        or run["partial"]
        or run["lock"] != plan["id"]
        or run["recipe"] != plan["recipe"]
    ):
        raise ValueError("This command requires the complete four-section study.")
    cfg = plan["recipe"]["main"]
    assert cfg["blocks"] == 60
    stats = recount(src, run)
    comparison = inference_stats.family(
        stats,
        cfg["method"],
        controls(plan["recipe"]),
        seed=cfg["seed"],
        bootstrap=cfg["bootstrap"],
    )
    reported = {
        r["arm"]: r for r in readcsv(src / "contrasts.csv") if r["family"] == "typing"
    }
    assert set(reported) == set(controls(plan["recipe"]))
    print("Oil-type mIoU (%) from the section counts | 60 draws per specimen")
    print(f"{'Training':<14} {'Pak':>8} {'Bentheimer':>12} {'Ketton':>8} {'Mean':>8}")
    for arm, name in METHODS.items():
        x = stats[arm]
        p, b, w = x.mean(axis=0)
        print(f"{name:<14} {p:8.3f} {b:12.3f} {w:8.3f} {x.mean():8.3f}")
    print("\nRimLift minus each control (points); 95% pointwise intervals")
    print(f"{'Control':<14} {'Change':>8} {'Interval':>18} {'Holm p':>12} {'Wins':>7}")
    for name, v in comparison.items():
        row = reported[name]
        for k in (
            "mean",
            "sd",
            "lo",
            "hi",
            "p",
            "p_holm",
            "bootlo",
            "boothi",
            "sign_p",
            "sign_p_holm",
            "win",
            "loss",
            "tie",
        ):
            if not math.isclose(float(row[k]), v[k], rel_tol=1e-8, abs_tol=1e-13):
                raise ValueError(f"recount differs for {name}/{k}")
        ci = f"[{v['lo']:+.3f}, {v['hi']:+.3f}]"
        print(
            f"{METHODS[name]:<14} {v['mean']:+8.3f} {ci:>18} {v['p_holm']:12.4g} {v['win']:4d}/60"
        )
    print(
        "Each difference averages the three rocks within a training draw.", flush=True
    )


def compare_tables(a, b):
    def same(x, y):
        if x == y:
            return True
        try:
            return math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-12)
        except (ValueError, TypeError):
            return False

    for i, (x, y) in enumerate(zip(readcsv(a), readcsv(b), strict=True)):
        if x.keys() != y.keys():
            raise ValueError(f"{b.name}: fields differ")
        for k, v in x.items():
            if not same(v, y[k]):
                raise ValueError(f"{b.name}: row {i + 1}, field {k} differs")


def full(src, dest):
    derived = {
        "sampling.csv",
        "retention.csv",
        "libraries.csv",
        "interfaces.csv",
        "summary.csv",
        "depth.csv",
        "transfer.csv",
        "shift.csv",
        "contrasts.csv",
        "differences.csv",
        "by_core.csv",
    }
    dest = dest.resolve()
    if dest.is_relative_to(src.resolve()):
        raise ValueError("Use a new directory outside the source results.")
    dest.mkdir(parents=True, exist_ok=False)
    stage = dest / "tables"
    stage.mkdir()
    for f in src.iterdir():
        if (
            f.is_file()
            and f.suffix in (".csv", ".npz", ".json")
            and f.name not in derived
        ):
            shutil.copyfile(f, stage / f.name)

    def run(script, *args):
        cmd = [sys.executable, "-B", "-X", "utf8", str(ROOT / script), *map(str, args)]
        print("\n" + script, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)

    run("analysis/inventory.py")
    run("analysis/geometry.py", "--out", stage, "--check", stage)
    run("analysis/sampling.py", "--tables", stage, "--check", stage)
    run("analysis/timelines.py", "--tables", stage)
    run("analysis/trace.py", "--tables", stage)
    run("analysis/shift.py", "--tables", stage)
    run("analysis/describe.py", "--tables", stage)
    for file in sorted(derived):
        compare_tables(src / file, stage / file)
    for script in ("cells", "notes", "evidence", "resources", "paired", "distribution", "benefit"):
        out = dest / ("figures" if script in ("paired", "distribution", "benefit") else "tab")
        run("art/" + script + ".py", "--tables", stage, "--out", out)
    print("Recomputed and checked all numerical summaries. Files:", dest)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit(
            "Run without -O or PYTHONOPTIMIZE to enable consistency checks."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", type=Path, help="write the reanalysis to a new directory"
    )
    opt = parser.parse_args()
    if not (RESULTS / "counts.npz").is_file():
        raise SystemExit(
            "Extract RimLift_Results.zip from Releases at the repository root first."
        )
    primary(RESULTS)
    if opt.full:
        full(RESULTS, opt.full)
