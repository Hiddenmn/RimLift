"""Optional GPU reruns from measured inputs; see README.md for data preparation.

The quick CPU result path is reproduce.py instead. Stages below are built
without reading evaluation scores. A gallery runs the first four-section
block for all three rocks. A full rerun checks the native input manifest,
fits the planned grid and supplemental controls, evaluates scan transfer,
measures runtime, extracts counts and rebuilds all tables and figures. Output stays in
the chosen experiment directory. Pass --dry-run to inspect the commands.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import sys
import subprocess

BASE = Path(__file__).resolve().parent


def pipeline(stage, root, d):
    normal = d / "main"
    tab = d / "results"
    tex = d / "tab"
    fig = d / "figures"
    raw = d / "fields"
    recipe = "code/recipe.json"
    lock = "code/lock.json"
    run = [
        "code/runner.py",
        "--root",
        root,
        "--recipe",
        recipe,
        "--lock",
        lock,
        "--out",
        normal,
    ]
    study = [
        [
            "robust/" + file + ".py",
            "--root",
            root,
            "--out",
            d / sub,
            *(["--runs", normal] if sub == "portability" else []),
        ]
        for sub, file in [
            ("texture", "sensitivity"),
            ("portability", "portability"),
            ("offset", "offset"),
            ("repeat", "repeat"),
            ("interventions", "intervene"),
            ("chain", "chain"),
            ("factor", "factor"),
        ]
    ]
    yield ["code/protocol.py", recipe, lock]
    yield ["code/corpus.py", "--root", root, "--manifest", "code/pixels.csv"]
    if stage == "gallery":
        run.extend(["--tag", "transfer", "generators", "--draw", "0"])
    if stage != "collect":
        yield run
    yield [*run, "--verify"]
    if stage != "gallery":
        for cmd in study:
            if stage != "collect":
                if "robust/portability.py" in cmd:
                    yield [*cmd, "--replay"]
                yield cmd
            yield [*cmd, "--verify"]
        yield ["analysis/metrics.py", "--runs", normal, "--out", tab]
        yield ["analysis/timelines.py", "--runs", normal, "--tables", tab]
        yield ["analysis/trace.py", "--root", root, "--tables", tab, "--lock", lock]
        yield ["analysis/describe.py", "--tables", tab]
        yield ["analysis/stacks.py", "--root", root, "--out", tab]
        yield ["analysis/shift.py", "--tables", tab]
        yield ["analysis/geometry.py", "--root", root, "--out", tab, "--check", tab]
        yield ["analysis/fitspace.py", "--root", root, "--tables", tab]
        yield ["analysis/tolerance.py", "--root", root, "--tables", tab]
        yield ["analysis/lattice.py", "--root", root, "--out", tab]
        yield ["analysis/contours.py", "--root", root, "--out", tab]
        yield [
            "analysis/support_check.py",
            "--root",
            root,
            "--parts",
            "--out",
            tab / "support_profiles.csv",
        ]
        yield ["analysis/sampling.py", "--tables", tab, "--check", tab]
        for sub, file in [
            ("texture", "collect"),
            ("portability", "offsite"),
            ("offset", "grid"),
            ("interventions", "restrict"),
            ("chain", "restrict"),
            ("factor", "conditioning"),
        ]:
            yield [
                "robust/" + file + ".py",
                "--runs",
                d / sub,
                "--tables",
                tab,
                *(["--lengths"] if sub == "chain" else []),
            ]
        yield [
            "robust/multiplicity.py",
            "--runs",
            d / "repeat",
            "--main",
            normal,
            "--tables",
            tab,
        ]
        timer = ["analysis/timing.py", "--root", root, "--tables", tab]
        if not (tab / "timing.csv").is_file():
            timer.append("--measure")
        yield timer
        for script in (
            "cells",
            "evidence",
            "resources",
            "paired",
            "distribution",
            "benefit",
        ):
            yield [
                "art/" + script + ".py",
                "--tables",
                tab,
                "--out",
                fig if script in ("paired", "distribution", "benefit") else tex,
            ]
    yield ["art/fields.py", "--runs", normal, "--root", root, "--out", raw]
    yield ["art/trajectory.py", "--runs", normal, "--root", root, "--out", raw / "B"]
    yield [
        "analysis/reuse.py",
        "--runs",
        normal,
        "--root",
        root,
        "--fields",
        raw,
        "--out",
        tab,
    ]
    yield ["analysis/levels.py", "--runs", normal, "--out", tab]
    yield ["art/notes.py", "--tables", tab, "--out", tex, "--fields", raw]
    yield ["art/flow.py", "--fields", raw / "B", "--out", fig]
    yield ["art/contrast.py", "--runs", normal, "--fields", raw / "B", "--out", fig]
    yield ["art/plates.py", "--fields", raw, "--out", fig]
    yield ["art/wall.py", "--root", root, "--out", fig]
    yield ["art/repetition.py", "--fields", raw, "--out", fig]
    if stage != "gallery":
        yield ["art/increments.py", "--fields", raw, "--tables", tab, "--out", fig]
        yield ["use/weights.py", "--runs", normal, "--tables", tab]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("gallery", "full", "collect"))
    p.add_argument("--root", type=Path, required=True, help="catalogued CT folder")
    p.add_argument(
        "--out", type=Path, required=True, help="new or matching rerun directory"
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--resume", action="store_true", help="continue an existing full or gallery run"
    )
    a = p.parse_args()
    d = a.out.resolve()
    data = a.root.resolve()
    if d.is_relative_to(data) or d == BASE or d.is_relative_to(BASE / "results"):
        p.error("choose a separate output, outside the data and the released results")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        p.error("run without -O or PYTHONOPTIMIZE")
    config = {
        k: json.loads(f.read_text(encoding="utf-8"))["id"]
        for k, f in [
            ("main", BASE / "code" / "lock.json"),
            *(
                (name, BASE / "robust" / (name + ".json"))
                for name in (
                    "plan",
                    "portability",
                    "offset",
                    "repeat",
                    "intervene",
                    "chain",
                    "factor",
                )
            ),
        ]
    }
    info = {"studies": config, "stage": "gallery" if a.stage == "gallery" else "full"}
    if not a.dry_run:
        if not data.is_dir():
            p.error("input folder not found")
        marker = d / "experiment_id.json"
        if a.resume or a.stage == "collect":
            if (
                not marker.is_file()
                or json.loads(marker.read_text(encoding="utf-8")) != info
            ):
                p.error("choose a matching rerun directory")
        else:
            if d.exists():
                p.error("choose a new output folder or request --resume")
            d.mkdir(parents=True)
            with marker.open("x", encoding="utf8") as f:
                json.dump(info, f, sort_keys=True)
    env = dict(os.environ)
    if env.get("ROCK_LABEL_ZIP"):
        env["ROCK_LABEL_ZIP"] = str(Path(env["ROCK_LABEL_ZIP"]).resolve())
    for n, row in enumerate(pipeline(a.stage, data, d), 1):
        print(
            f"{n:2d}.", subprocess.list2cmdline(["python", *map(str, row)]), flush=True
        )
        if not a.dry_run:
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-u", *map(str, row)],
                cwd=BASE,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
