"""CT sections paired to author-provided indexed annotations. No resampling here.

ROCK_CT is the data directory; the normalized layout and the original research
layout are supported. ROCK_LABEL_ZIP, when set, names the public mask archive.
Image data are never fetched by the training or evaluation programs.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import os
from zipfile import ZipFile
import numpy as np
from PIL import Image
from cohort import CORES, SCANS, DOMAIN, NAME, PILOT, RESERVE, START, END, Episode, scan_test

HERE = Path(__file__).resolve().parent
LABEL_ARCHIVE_SHA256 = "4944b9b19c58e64b61daac01aadadc65f7d7af9be82de422fe72b55b3fd972dc"
NAMES = ("background", "rock", "water", "film", "corner", "droplet", "column", "cluster")


@dataclass(frozen=True)
class Pair:
    key: str
    x: np.ndarray
    y: np.ndarray
    digest: str


def specs(c, i):
    rock = SCANS[c]
    if (
        i < 0
        or (rock == "P" and i >= 760)
        or (rock == "B" and not 50 <= i < 770)
        or (rock == "W" and i >= 1000)
    ):
        raise ValueError((c, i))
    if rock == "P":
        stage = dict(P="WI", A="Oil", N6="NPI-006", N12="NPI-012")[c]
        stem = stage + "-Reconstructed"
        a = Path(stage + "过滤") / (stem + ("" if c == "A" else "0000") + f".filtered{i:03d}.tif")
        stem += "" if c in ("A", "P") else "0000"
        m = Path(stage.lower() + "语义分割图") / (
            stem + f".filtered{i:03d}_semantic_8bit_palette.tif"
        )
        return a, m, "resources/实验/" + m.as_posix()
    if rock == "B":
        stem = "Core_1_imbFo0_3_45_zoom"
        a = Path("扩展数据2") / stem / f"{stem}{i:03d}.tif"
        group = "bentheimer_core1"
    else:
        stage = dict(W="base", WM="middle")[c]
        stem = f"WF1_{stage}_1030x1033x1000_16bu"
        a = Path("扩展数据1") / stem / f"{stem}{i:04d}.tif"
        group = "wf1_" + stage
    m = Path("labels") / group / (a.stem + ".png")
    return (
        a,
        Path("扩展数据八类标签") / m,
        "resources/实验/external_eightclass_adaptation_20261003/frozen_labels/" + m.as_posix(),
    )


def root():
    if not os.environ.get("ROCK_CT"):
        raise RuntimeError("Set ROCK_CT to the data directory. See DATA.md.")
    return Path(os.environ["ROCK_CT"])


def paths(c, i):
    a, b, z = specs(c, i)
    folder = root()
    direct = folder / c
    ct = direct / f"{i:04d}_ct.tif"
    mask = direct / f"{i:04d}_mask.png"
    return (ct if ct.is_file() else folder / a, mask if mask.is_file() else folder / b, z)


@lru_cache(1)
def archive():
    location = Path(os.environ["ROCK_LABEL_ZIP"])
    h = sha256()
    with location.open("rb") as f:
        for u in iter(lambda: f.read(2**20), b""):
            h.update(u)
    if h.hexdigest() != LABEL_ARCHIVE_SHA256:
        raise ValueError("Not the v0.1.0 label ZIP. Check the download checksum.")
    return ZipFile(location)


def label(c, i):
    _, p, name = paths(c, i)
    if os.environ.get("ROCK_LABEL_ZIP"):
        f = archive()
        if f.getinfo(name).file_size > 8_000_000:
            raise ValueError(name)
        p = BytesIO(f.read(name))
    with Image.open(p) as f:
        if f.mode not in ("P", "L") or f.n_frames != 1:
            raise ValueError((name, f.mode))
        y = np.array(f)
    if y.dtype != np.uint8 or y.max() > 7 or y.shape != DOMAIN[SCANS[c]]:
        raise ValueError(name)
    return y


def paired(c, i):
    a, _, _ = paths(c, i)
    with Image.open(a) as f:
        if f.n_frames != 1:
            raise ValueError(a.name)
        x = np.array(f)
    rock = SCANS[c]
    target_type = np.uint8 if rock == "P" else np.uint16
    if x.dtype != target_type or x.shape != DOMAIN[rock]:
        raise ValueError((c, i, x.shape, x.dtype))
    y = label(c, i)
    h = sha256(x.astype("<u2", copy=False) if target_type == np.uint16 else x)
    h.update(y)
    x = x.astype(np.float32) / np.iinfo(x.dtype).max
    x.setflags(write=False)
    y.setflags(write=False)
    return Pair(f"{c}/{i}", x, y, h.hexdigest())


def support(e: Episode):
    e.verify()
    a = [paired(e.core, z) for z in e.support]
    if len({p.digest for p in a}) != len(a):
        raise ValueError("duplicate support data")
    return a


class Evaluation:
    """Select exactly one evaluation split per process, keyed by scan code.

    In pilot mode the reserved arrays cannot be requested. For the final runs,
    the launcher passes the name of a signed-off protocol and verifies its hash.
    """

    def __init__(self, final=False):
        self.final = final

    def sections(self, c):
        if self.final:
            return scan_test(c)
        if c not in CORES:
            raise ValueError("No transfer set in development mode")
        return PILOT[c]

    @lru_cache(len(SCANS))
    def pairs(self, c):
        indices = self.sections(c)
        if not self.final:
            assert set(indices).isdisjoint(RESERVE[SCANS[c]])
        assert set(indices).isdisjoint(range(START, END))
        return tuple(paired(c, i) for i in indices)


def inventory(rows):
    return {r.key: r.digest for r in rows}


if __name__ == "__main__":
    import argparse
    import csv

    ui = argparse.ArgumentParser()
    ui.add_argument("--root", type=Path, required=True)
    ui.add_argument("--manifest", type=Path, help="check exactly the pairs in pixels.csv")
    args = ui.parse_args()
    os.environ["ROCK_CT"] = str(args.root)
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError("empty manifest")
        for v in rows:
            r = paired(v["scan"], int(v["z"]))
            if r.digest != v["pair_sha256"]:
                raise ValueError("pixel mismatch: " + r.key)
        print(len(rows), "CT and annotation pairs verified")
        raise SystemExit(0)
    # Accessible names only. Never require reading a test image to check layout.
    for c in SCANS:
        need = (tuple(range(START, END)) if c in CORES else ()) + scan_test(c)
        absent = []
        for i in sorted(set(need)):
            x, y, m = paths(c, i)
            if not x.is_file():
                absent.append(x.name)
            if not os.environ.get("ROCK_LABEL_ZIP") and not y.is_file():
                absent.append(y.name)
        print(NAME[c], len(set(need)), "pairs expected; absent files", len(absent), absent[:3])
