"""Reconstruct RimLift's indexed masks from the two annotation downloads."""

import argparse
import csv
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("RimLift_OilTypes.zip", "RimLift_NonOil.zip")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(archive, key, shape):
    with Image.open(BytesIO(archive.read(key))) as im:
        if im.mode != "L" or im.size != shape[::-1] or im.n_frames != 1:
            raise ValueError("Unexpected label image: " + key)
        return np.array(im)


def restore(directory, out=None):
    expected = {n: h for h, n in (l.split("  ", 1) for l in
                (ROOT / "ASSETS.sha256").read_text(encoding="utf8").splitlines())}
    for name in NAMES:
        if digest(directory / name) != expected[name]:
            raise ValueError("Unexpected archive checksum: " + name)
    with (ROOT / "code/pixels.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    written = 0
    with ZipFile(directory / NAMES[0]) as a, ZipFile(directory / NAMES[1]) as b:
        for row in rows:
            source = f"{row['scan']}/{int(row['z']):04d}"
            shape = (int(row["h"]), int(row["w"]))
            oil = read(a, "oil/" + source + ".png", shape)
            material = read(b, "non_oil/" + source + ".png", shape)
            replace = material == 255
            if not np.array_equal(replace, oil != 0):
                raise ValueError("Incompatible layers: " + source)
            mask = np.where(replace, oil, material)
            if hashlib.sha256(mask).hexdigest() != row["mask_sha256"]:
                raise ValueError("Unexpected mask: " + source)
            if out is None:
                continue
            target = out / (source + "_mask.png")
            if target.exists():
                with Image.open(target) as im:
                    if im.mode not in ("L", "P") or not np.array_equal(mask, np.array(im)):
                        raise FileExistsError("Different mask already present: " + str(target))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                Image.fromarray(mask).save(f, "PNG", compress_level=2)
            written += 1
    print(f"{len(rows)} eight-class masks verified, {written} new files written.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, default=ROOT, help="Folder with both ZIP files")
    p.add_argument("--out", type=Path, help="DATA folder. Omit for verification only.")
    args = p.parse_args()
    restore(args.archives, args.out)
