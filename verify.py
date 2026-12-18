"""Check RimLift source files, optional release assets and extracted counts.

No external dependencies. For a numerical reanalysis use reproduce.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(path, root):
    found = set()
    for line in path.read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        parts = PurePosixPath(name).parts
        if (
            not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
            or name in found
            or ".." in parts
        ):
            raise ValueError(f"{path.name}: bad entry: {line}")
        entry = (root / name).resolve()
        if not entry.is_relative_to(root) or not entry.is_file():
            raise FileNotFoundError(name)
        if sha(entry) != digest:
            raise ValueError("SHA-256 mismatch: " + name)
        found.add(name)
    if not found:
        raise ValueError("An empty manifest cannot be verified")
    print(f"{path.name}: {len(found)} files match.")
    return found


def study(root):
    parent = None
    for file in (
        "code/lock.json",
        "robust/plan.json",
        "robust/portability.json",
        "robust/offset.json",
        "robust/repeat.json",
        "robust/intervene.json",
        "robust/chain.json",
        "robust/factor.json",
    ):
        path = root / file
        info = json.loads(path.read_text(encoding="utf8"))
        expected = info.pop("id")
        raw = json.dumps(
            info,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        if expected != hashlib.sha256(raw.encode()).hexdigest():
            raise ValueError(file)
        if parent is None:
            parent = expected
            if info["recipe"] != json.loads(
                (root / "code/recipe.json").read_text(encoding="utf8")
            ):
                raise ValueError("The recipe differs from the study description")
            if set(info["sources"]) != {f.name for f in path.parent.glob("*.py")}:
                raise ValueError("Unexpected source files under code/")
        elif info["parent"] != parent:
            raise ValueError("Unexpected comparison ID: " + file)
        for name, digest in info["sources"].items():
            if not re.fullmatch(r"[A-Za-z0-9_]+\.py", name):
                raise ValueError("Invalid source file " + name)
            b = (path.parent / name).read_text(encoding="utf8").encode()
            if hashlib.sha256(b).hexdigest() != digest:
                raise ValueError("Unexpected source version: " + name)
    return parent


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--companions", type=Path)
    arg = ap.parse_args()
    inventory = manifest(ROOT / "SHA256SUMS", ROOT)
    if not {"verify.py", "code/lock.json", "ASSETS.sha256", "RESULTS.sha256"}.issubset(
        inventory
    ):
        raise ValueError("Incomplete source distribution")
    print("Study:", study(ROOT))
    if arg.companions:
        manifest(ROOT / "ASSETS.sha256", arg.companions.resolve())
    if (ROOT / "results").exists():
        data = manifest(ROOT / "RESULTS.sha256", ROOT)
        if not {
            "results/counts.npz",
            "results/scores.csv",
            "results/learning.npz",
        }.issubset(data):
            raise ValueError("Incomplete results distribution")
    else:
        print(
            "Source only. Extract RimLift_Results.zip here to verify and recount the numerical results."
        )
