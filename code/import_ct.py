"""Stage exact, user-supplied CT planes using the pixel manifest.

Examples and data sources are in DATA.md. No network requests or automatic
orientation guesses. No conversion of original Pak scans into filtered images.
"""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
from hashlib import sha256
import numpy as np
from PIL import Image
from cohort import DOMAIN, SCANS, START, END
from corpus import specs


def dtype(key):
    return np.dtype("u1" if SCANS[key] == "P" else "<u2")


def digest(a, key):
    return sha256(np.ascontiguousarray(a, dtype=dtype(key))).hexdigest()


def read_pixels(path, c, scope):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for item in csv.DictReader(fh):
            if item["scan"] != c:
                continue
            if scope != "all" and item["role"] != scope:
                continue
            i = int(item["z"])
            specs(c, i)
            if item["role"] == "support" and not START <= i < END:
                raise ValueError("invalid support position")
            if i in rows:
                raise ValueError("duplicate plane")
            rows[i] = item["ct_sha256"]
    if not rows:
        raise ValueError("no requested planes in the manifest")
    return rows


def read_stack(raw, key, header=0):
    typ = dtype(key)
    h, w = DOMAIN[SCANS[key]]
    m = h * w * typ.itemsize
    size = raw.stat().st_size
    if not (0 <= header < size) or (size - header) % m:
        raise ValueError("volume length is inconsistent with plane size and header")
    return np.memmap(raw, dtype=typ, mode="r", offset=header, shape=((size - header) // m, h, w))


def single(path, key):
    with Image.open(path) as f:
        if f.n_frames != 1:
            raise ValueError("expected a single plane: " + path.name)
        a = np.array(f)
    if a.shape != DOMAIN[SCANS[key]] or a.dtype.kind != "u" or a.itemsize != dtype(key).itemsize:
        raise ValueError("wrong grid or bit depth: " + path.name)
    return a


def stage(c, i, folder, vol, args):
    if vol is not None:
        ix = i + args.offset
        if not 0 <= ix < len(vol):
            raise IndexError(ix)
        a = vol[-ix - 1 if args.reverse_z else ix]
    else:
        if args.pattern:
            name = args.pattern.format(z=i)
        else:
            name = specs(c, i)[0].name
        path = (folder / name).resolve()
        if folder not in path.parents:
            raise ValueError("unexpected TIFF path")
        a = single(path, c)
    if args.flip_y:
        a = a[::-1]
    if args.flip_x:
        a = a[:, ::-1]
    return np.ascontiguousarray(a, dtype=dtype(c))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", choices=SCANS)
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("pixels.csv"))
    p.add_argument("--role", choices=["all", "support", "evaluation"], default="all")
    p.add_argument("--out", type=Path, help="omit to verify the inputs without copying anything")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--folder", type=Path, help="directory with individual TIFF files")
    group.add_argument("--raw", type=Path, help="unsigned, little-endian, x fastest")
    p.add_argument("--pattern", help="TIFF basename, e.g. {z:04d}_ct.tif")
    p.add_argument("--header", default=0, type=int, help="byte count before first raw plane")
    p.add_argument("--offset", default=0, type=int, help="raw index = z + offset before reversal")
    p.add_argument("--reverse-z", action="store_true")
    p.add_argument("--flip-x", action="store_true")
    p.add_argument("--flip-y", action="store_true")
    args = p.parse_args()
    c = args.scan
    if args.folder and (args.offset or args.header or args.reverse_z):
        p.error("raw flags on a TIFF directory")
    if args.pattern and not args.folder:
        p.error("--pattern requires --folder")
    rows = read_pixels(args.manifest, c, args.role)
    vol = read_stack(args.raw, c, args.header) if args.raw else None
    folder = args.folder.resolve() if args.folder else None

    def checked(i):
        a = stage(c, i, folder, vol, args)
        if digest(a, c) != rows[i]:
            raise ValueError(
                f"{c}/{i} does not match the expected native pixels. "
                "Check volume, filtering, offset, depth and orientation."
            )
        return a

    for i in sorted(rows):
        checked(i)
    print(c, len(rows), "source planes verified")
    if args.out:
        dest = args.out / c
        dest.mkdir(parents=True, exist_ok=True)
        for i in sorted(rows):
            path = dest / f"{i:04d}_ct.tif"
            if not path.exists():
                a = checked(i)
                with path.open("xb") as f:
                    Image.fromarray(a).save(f, format="TIFF")
            if digest(single(path, c), c) != rows[i]:
                raise ValueError("existing file differs: " + path.name)
        print("Staged and checked", len(rows), "CT sections in", dest)


if __name__ == "__main__":
    main()
