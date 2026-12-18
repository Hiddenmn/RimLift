"""Check a generator and a U-Net per rock; package tensors only on request.

Archive entries are fixed. The recipient extracts this file in the project
root, next to code, analysis and results. Existing output archives are never
overwritten. The ZIP contains only tensor state dictionaries and an index.
"""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import cohort
import learner
import network
import storefront as st

MODEL = "generator_graft_rim_tube_8_12_0.pt"
READER = "reader.pt"


def lookup(root, key, file):
    if file == MODEL:
        return root / "generators" / key / file
    if file == READER:
        return root / "runs" / key / "u" / "graft" / file
    raise ValueError(file)


def check_net(path, meta, kind):
    if st.sha(path) != meta["sha256"]:
        raise ValueError("unexpected file digest: " + path.name)
    net = network.RenderNet(12, 2) if kind == MODEL else learner.PlainUNet()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    assert st.network_hash(net) == meta["signature"]
    assert sum(p.numel() for p in net.parameters()) == meta["params"]
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    return net.eval()


def inspect(args):
    torch.set_num_threads(2)
    plan = st.read(BASE / "code" / "lock.json")
    assert st.freeze_code() == plan["sources"]
    sources = {}
    out = {}
    if args.runs is None:
        known = st.read(BASE / "weights" / "index.json")
    else:
        known = None
    fits = args.tables / "fits.csv"
    if fits.is_file():
        with fits.open(encoding="utf8") as stream:
            use = {
                r["item"]: r
                for r in csv.DictReader(stream)
                if r["arm"] == "graft" and r["reader"] == "u"
            }
    for c in args.cores:
        e = cohort.episode(c, 0, 4)
        key = e.key
        if args.runs is not None:
            rec = st.read(lookup(args.runs, key, READER).parent / "result.json")
            assert rec["lock"] == plan["id"]
            gen = rec["supply"]["model"]["generator"]
            desc = {
                "lock": plan["id"],
                "episode": e.properties(),
                "scale": rec["scale"],
                MODEL: dict(
                    sha256=gen["sha256"], signature=gen["weights"], params=gen["params"]
                ),
                READER: dict(
                    sha256=rec["files"][READER],
                    signature=rec["model"],
                    params=rec["nparams"],
                ),
            }
        else:
            desc = known[key]
        assert desc["lock"] == plan["id"]
        assert st.dump(desc["episode"]) == st.dump(e.properties())
        if fits.is_file():
            r = use[key + "/u/graft"]
            assert r["reader_digest"] == desc[READER]["signature"]
            assert r["gen_digest"] == desc[MODEL]["signature"]
            for name in ("rock", "unit", "polarity"):
                assert float(r[name]) == desc["scale"][name]
        out[key] = desc
        for filename in (MODEL, READER):
            rel = "weights/" + key + "/" + filename
            real = lookup(args.runs, key, filename) if args.runs else BASE / rel
            check_net(real, desc[filename], filename)
            sources[rel] = real
            print(key, filename, desc[filename]["params"], "parameters")
    if args.zip:
        if not fits.is_file() or args.cores != cohort.CORES:
            raise ValueError("complete matches required for archiving")
        args.zip.parent.mkdir(exist_ok=True, parents=True)
        with ZipFile(args.zip, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
            z.writestr("weights/index.json", st.dump(out) + "\n")
            for rel, path in sorted(sources.items()):
                z.write(path, rel)
        with ZipFile(args.zip) as z:
            assert z.testzip() is None
            assert set(z.namelist()) == set(sources) | {"weights/index.json"}
        print(args.zip.name, st.sha(args.zip))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs", type=Path, help="local training logs (default: unpacked archive)"
    )
    p.add_argument("--zip", type=Path, help="build an archive from the logged fits")
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--cores", default=cohort.CORES)
    inspect(p.parse_args())
