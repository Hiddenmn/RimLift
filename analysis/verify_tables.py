"""Recalculate section-stack scores and interface discrepancies from shared counts.

No GPU, model, CT file, mask, or network connection is needed. The source
package and counts are sufficient. The comparisons in analyze.py depend on
these checks, not on values copied from a typeset table.
"""

from __future__ import annotations
from pathlib import Path
import csv
import hashlib
import argparse
import sys
from collections import Counter
import numpy as np
from metrics import canon, read, hobj, ref_scores, flatten, check_close, ARRAYS, LABELS
from diagnosis import disagreement
from trace import rows as path_rows

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
import cohort


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_fields(row, expected):
    for name, x in expected.items():
        item = row.get(name)
        if isinstance(x, str):
            if item != x:
                raise ValueError((row.get("item"), name, item, x))
        elif x is None:
            if item not in ("", None):
                raise ValueError((row.get("item"), name, item, x))
        else:
            if item is None or item == "":
                raise ValueError(("missing", row.get("item"), name))
            check_close(float(item), x, name)


def check_lock(base=BASE):
    src = base / "code"
    plan = read(src / "lock.json")
    copy = dict(plan)
    del copy["id"]
    if hobj(copy) != plan["id"]:
        raise ValueError("lock digest")
    if read(src / "recipe.json") != plan["recipe"]:
        raise ValueError("recipe")
    for name, expected in plan["sources"].items():
        got = hashlib.sha256(
            (src / name).read_text(encoding="utf8").encode()
        ).hexdigest()
        if got != expected:
            raise ValueError("Unexpected source change: " + name)
    return plan


def expansion(plan):
    r = plan["recipe"]
    pairs = {}
    for row in load_csv(BASE / "code" / "pixels.csv"):
        key = row["scan"] + "/" + row["z"]
        if key in pairs:
            raise ValueError("duplicate pixel entry " + key)
        pairs[key] = row["pair_sha256"]
    if len(set(pairs.values())) != len(pairs):
        raise ValueError("duplicate CT + mask")
    tasks = {}
    for g in r["groups"]:
        for i in range(g.get("start", 0), g["stop"]):
            for n in g["n"]:
                for c in g.get("cores", cohort.CORES):
                    ep = cohort.episode(c, i, n)
                    if canon(ep.properties()) != canon(
                        plan["spec"]["training"][ep.key]
                    ):
                        raise ValueError("support " + ep.key)
                    train = {f"{c}/{j}": pairs[f"{c}/{j}"] for j in ep.support}
                    scans = [c]
                    if i < g.get("stage", 0):
                        scans.extend(cohort.TRANSFER[c])
                    if g.get("cross"):
                        scans.extend(k for k in cohort.CORES if k != c)
                    for scan in scans:
                        for j in cohort.scan_test(scan):
                            if pairs[f"{scan}/{j}"] in train.values():
                                raise ValueError("overlap")
                    for reader in g["readers"]:
                        for arm in g["arms"]:
                            name = "/".join((ep.key, reader, arm))
                            if name in tasks:
                                raise ValueError("repeated job " + name)
                            tasks[name] = (
                                dict(
                                    item=name,
                                    source=c,
                                    tag=g["tag"],
                                    block=i,
                                    n=n,
                                    seed=ep.seed,
                                    reader=reader,
                                    steps=r["readers"][reader]["steps"],
                                    arm=arm,
                                ),
                                scans,
                                hobj(train),
                            )
    if (
        len(tasks) != plan["steps"]
        or Counter(t[0]["tag"] for t in tasks.values()) != plan["fit_count"]
    ):
        raise ValueError("job expansion")
    return tasks


def check_tables(folder, require_final=True, require_interfaces=True):
    run = read(folder / "run.json")
    if require_final and (not run["final"] or run["partial"]):
        raise ValueError("A complete, locked collection is required")
    tasks = None
    if run["final"]:
        plan = check_lock()
        if (
            run["recipe"] != plan["recipe"]
            or run["lock"] != plan["id"]
            or run["code"] != plan["sources"]
        ):
            raise ValueError("run differs from the locked study")
        tasks = expansion(plan)
    fits = load_csv(folder / "fits.csv")
    scores = load_csv(folder / "scores.csv")
    index = {r["item"]: r for r in fits}
    if len(index) != len(fits):
        raise ValueError("duplicate fits")
    if tasks is not None and not run["partial"] and set(index) != set(tasks):
        raise ValueError("fit coverage")
    seen = {}

    def once(tag, val):
        if seen.setdefault(tag, val) != val:
            raise ValueError(("changed measurement", tag))

    with np.load(folder / "counts.npz", allow_pickle=False) as f:
        sections = f["sections"]
        zones = f["zones"]
        hist = {k: f[k] for k in ARRAYS}
    for item in (sections, zones, *hist.values()):
        if item.dtype.kind not in "iu" or np.any(item < 0):
            raise ValueError("expected nonnegative integer counts")
    if sections.shape[1] != 80 or zones.shape != (len(scores), 3, 8, 8):
        raise ValueError("section or zone axis")
    ids = []
    outcomes = set()
    for r in fits:
        name = r["item"]
        if tasks is not None:
            meta, scans, inventory = tasks[name]
            check_fields(r, dict(**meta, training_digest=inventory))
        else:
            scans = [r["source"]]
        outcomes.update((name, c) for c in scans)
        episode = name.split("/")[0]
        once((episode, "support"), (r["rock"], r["unit"], r["training_digest"]))
        total = sum(int(r["seen_" + k]) for k in LABELS)
        cfg = run["recipe"]["readers"][r["reader"]]
        expected = int(r["steps"]) * cfg.get("patch", 160) ** 2 * cfg.get("batch", 6)
        if total != expected:
            raise ValueError("reader supervision amount")
        if r.get("placement"):
            key = (episode, r["load"], r["beta"])
            once(key, (r["placement"], r["oil_counts_digest"], r["oil_geometry"]))
            once(key + (r["reader"],), r["seen_oil_by_step_sha"])
        if r.get("views_digest"):
            once((episode, r["arm"], "panels"), r["views_digest"])
        if r.get("hist_index"):
            j = int(r["hist_index"])
            ids.append(j)
            if int(r["n_aux"]):
                qty = [int(r["aux_" + label]) for label in LABELS]
                np.testing.assert_array_equal(hist["gray"][j].sum(-1), qty)
            ray = hist["ray"][j]
            assert np.all(np.diff(ray.sum(-1)) <= 0)
            np.testing.assert_array_equal(hist["edge"][j, 0].sum(0), ray[0])
            a = hist["faces"][j].sum((1, 2))
            np.testing.assert_array_equal(hist["edge"][j].sum(-1), np.stack([a, a, a]))
    if sorted(ids) != list(range(len(ids))) or any(
        len(h) != len(ids) for h in hist.values()
    ):
        raise ValueError("interface index differs")
    offset = 0
    for j, r in enumerate(scores):
        t = r["item"], r["scan"]
        if t not in outcomes:
            raise ValueError(("extra evaluation", t))
        outcomes.remove(t)
        if tasks is not None:
            check_fields(r, tasks[t[0]][0])
        if int(r["start"]) != offset:
            raise ValueError("offset")
        q = r["scan"]
        expected = (
            "same"
            if q == r["source"]
            else "stage"
            if cohort.SCANS[q] == r["source"]
            else "other"
        )
        if r["mode"] != expected:
            raise ValueError(t)
        n = int(r["planes"])
        sub = sections[offset : offset + n]
        depths = cohort.scan_test(q) if run["final"] else cohort.PILOT[q]
        np.testing.assert_array_equal(sub[:, 0], depths)
        offset += n
        cm = sub[:, 1:65].reshape(-1, 8, 8)
        prof = sub[:, 65:].reshape(-1, 5, 3)
        if np.any(cm.sum((1, 2)) != np.prod(cohort.DOMAIN[cohort.SCANS[q]])):
            raise ValueError("image size " + q)
        np.testing.assert_array_equal(zones[j].sum(0), cm.sum(0))
        once(
            (q, "truth"),
            (cm.sum(2).tobytes(), prof[:, :, 0].tobytes(), zones[j].sum(2).tobytes()),
        )
        vals = dict(**flatten(ref_scores(cm, prof)), **disagreement(zones[j]))
        check_fields(r, vals)
        if (
            abs(vals["error_wrong"] + vals["error_presence"] + vals["oil5"] - 100)
            > 1e-8
        ):
            raise ValueError("incomplete IoU error partition")
    if outcomes or offset != len(sections):
        raise ValueError("missing evaluations")
    if require_interfaces:
        expected = path_rows(folder)
        observed = load_csv(folder / "interfaces.csv")
        if len(expected) != len(ids):
            raise ValueError("missing histogram comparisons")
        for a, b in zip(observed, expected, strict=True):
            check_fields(a, b)
    print(
        f"Verified {len(fits)} fits, {len(scores)} stack scores, {offset} sections and {len(ids)} histogram sets."
    )
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument(
        "--test",
        action="store_true",
        help="also accept development or incomplete inputs",
    )
    p.add_argument("--skip-interfaces", action="store_true")
    opt = p.parse_args()
    check_tables(opt.tables, not opt.test, not opt.skip_interfaces)
