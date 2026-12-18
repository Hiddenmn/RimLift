"""One CPU smoke test using the weights archive and an artificial input.

Only the known seven archive members are read, and none is executed.
The tiny temporary exercise is independent of all article data tables.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import augment
import segment
from weights import BASE, MODEL, READER, check_net, cohort, st, torch


def trial(file):
    torch.set_num_threads(3)
    with TemporaryDirectory(prefix="rimlift-demo-") as td, ZipFile(file) as z:
        folder = Path(td)
        src = folder / "weights"
        tag = st.read(BASE / "code" / "lock.json")["id"]
        names = {"weights/index.json"}
        for rock in cohort.CORES:
            for model in (MODEL, READER):
                names.add(f"weights/{rock}004_000/{model}")
        if len(z.infolist()) != 7 or set(z.namelist()) != names:
            raise ValueError("unexpected members")
        for name in sorted(names):
            entry = z.getinfo(name)
            if entry.file_size > 40_000_000:
                raise ValueError("unexpected tensor size")
            if not (folder / name).resolve().is_relative_to(folder.resolve()):
                raise ValueError(name)
            z.extract(entry, folder)
        rec = st.read(src / "index.json")
        for k in cohort.CORES:
            key = cohort.episode(k, 0).key
            assert rec[key]["lock"] == tag
            for model in (MODEL, READER):
                check_net(src / key / model, rec[key][model], model)
        dest = folder / "example"
        aug = SimpleNamespace(
            demo=True,
            preview=True,
            study=None,
            device="cpu",
            fit=False,
            count=2,
            weights=src / "B004_000" / MODEL,
            seed=321,
            out=dest,
        )
        augment.run(aug)
        assert (dest / "preview.pdf").read_bytes().startswith(b"%PDF-")
        data = dest / "pairs.npz"
        assert st.read(dest / "pairs.json")["sha256"] == st.sha(data)
        with np.load(data, allow_pickle=False) as p:
            x, y = p["ct"], p["mask"]
        assert x.shape == y.shape == (2, 154, 163) and np.isfinite(x).all()
        assert set(np.unique(y)).issubset(range(8)) and (y >= 3).any()
        support = folder / "stack.npz"
        np.savez_compressed(support, ct=augment.toy()[0], mask=augment.toy()[1])
        aug.support = support
        aug.out = folder / "second"
        aug.demo = False
        aug.preview = False
        augment.run(aug)
        assert not (aug.out / "preview.pdf").exists()
        with np.load(aug.out / "pairs.npz", allow_pickle=False) as p:
            np.testing.assert_array_equal(y, p["mask"])
            np.testing.assert_allclose(x, p["ct"], atol=2.0e-5, rtol=5.0e-5)
        reader = SimpleNamespace(
            ct=data,
            source="B",
            device="cpu",
            scaled=True,
            weights=src,
            out=folder / "pred.npy",
        )
        segment.run(reader)
        pred = np.load(reader.out, allow_pickle=False)
        assert pred.shape == x.shape and np.max(pred) <= 7
        print(
            "Passed: archived tensors, pair generation and preview, custom input and segmentation on CPU."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    trial(args.archive)
