"""Verify or recreate the companion of exact filtered Pak CT inputs.

Uses the reader-independent pixel inventory. Never downloads or uploads
anything. Only four specific filtered series, without original TIFF tags.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import os
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
from corpus import paths

SERIES = ("P", "A", "N6", "N12")


def members():
    expected = {}
    rows = []
    with (BASE / "code" / "pixels.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            c = r["scan"]
            if c not in SERIES:
                continue
            z = int(r["z"])
            name = f"{c}/{z:04d}_ct.tif"
            assert name not in expected and int(r["bits"]) == 8
            assert int(r["h"]) == int(r["w"]) == 1024
            expected[name] = (c, z, r["ct_sha256"])
            rows.append([name, c, z, r["role"], r["ct_sha256"]])
    assert len(expected) == 498
    for s in SERIES:
        actual = {z for c, z, sha in expected.values() if c == s}
        want = (
            set(range(12, 65, 4))
            if s != "P"
            else set(range(12, 68)) | set(range(120, 520))
        )
        assert want == actual
    txt = StringIO()
    writer = csv.writer(txt, lineterminator="\n")
    writer.writerow(["file", "scan", "z", "role", "ct_sha256"])
    writer.writerows(rows)
    note = (BASE / "use" / "Pak_sources.md").read_text(encoding="utf8").encode()
    return expected, {"Pak_sources.md": note, "Pak_pixels.csv": txt.getvalue().encode()}


def byteplane(source, sha):
    with Image.open(source) as f:
        if f.mode != "L" or f.n_frames != 1 or f.size != (1024, 1024):
            raise ValueError("not a single 8-bit Pak plane")
        a = np.asarray(f, dtype=np.uint8)
    if hashlib.sha256(a.tobytes()).hexdigest() != sha:
        raise ValueError("pixel digest mismatch")
    return a


def build(archive, root):
    os.environ["ROCK_CT"] = str(root.resolve())
    img, entries = members()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "x") as f:
        for key, data in entries.items():
            f.writestr(ZipInfo(key), data)
        for key, (c, z, sha) in img.items():
            a = byteplane(paths(c, z)[0], sha)
            im = BytesIO()
            Image.fromarray(a).save(im, format="TIFF", compression="raw")
            f.writestr(
                ZipInfo(key), im.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=2
            )


def verify(archive):
    img, entries = members()
    with ZipFile(archive) as f:
        assert len(f.infolist()) == len(img) + len(entries)
        assert set(f.namelist()) == set(img) | set(entries)
        for key, data in entries.items():
            assert f.read(key).replace(b"\r\n", b"\n") == data
        for key, (_, _, sha) in img.items():
            byteplane(BytesIO(f.read(key)), sha)
    with archive.open("rb") as f:
        print(
            len(img),
            "Pak planes verified",
            hashlib.file_digest(f, "sha256").hexdigest(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--check", type=Path)
    cmd.add_argument("--create", type=Path)
    p.add_argument("--root", type=Path)
    args = p.parse_args()
    if args.create:
        if not args.root:
            p.error("--root is required for --create")
        build(args.create, args.root)
    verify(args.check or args.create)
