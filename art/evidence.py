"""Create editable result rows directly from balanced summaries.

Use --preview only for typesetting proofs in a scratch directory. It
prints no tests or intervals, and never overwrites the paper tables.
The output files have no header: column names are in the article sources.
"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import math
import statistics as st
from collections import Counter
from cells import BASE, NAMES, CORES, TYPES, Table, num, rows


MAIN = ("d4", "fixed", "layout", "wide", "redraw", "graft")
THREE = ("d4", "layout", "graft")
FOUR = MAIN[2:]
EXTRA = (
    "balance",
    "strong",
    "medaug",
    "cutmix",
    "classmix",
    "paste",
    "seal",
    "additive",
    "attenuate",
    "screen",
    "blur",
    "epsilon",
    "bits",
    "sequence",
    "material",
    "material_placed",
)
VAR = (
    "graft_static",
    "fiber",
    "graft_oil",
    "graft_all",
    "graft_free",
    "graft_pixel",
    "graft_orth",
    "graft_drift",
    "graft_post",
    "graft_mean",
)
DIAG = tuple(s for s in VAR if s != "graft_static") + ("wide",)
DISPLAY = {
    "d4": "Measured",
    "fixed": "Fixed mask",
    "layout": "Copy",
    "wide": "Wide copy",
    "redraw": "Redraw",
    "graft": "RimLift",
    "strong": "Strong transforms",
    "balance": "Balanced crops",
    "medaug": "MedAugment",
    "cutmix": "CutMix",
    "classmix": "ClassMix",
    "paste": "Object paste",
    "seal": "Guarded paste",
    "additive": "Additive copy",
    "attenuate": "Feathered copy",
    "screen": "Screened blend",
    "blur": "Blurred edge",
    "epsilon": "Noise prediction",
    "bits": "Joint bits",
    "sequence": "Mask then CT",
    "material": "Bridge, observed",
    "material_placed": "Bridge, relocated",
    "graft_mean": "Regression",
    "graft_orth": "Oil-only lift",
    "graft_oil": "Free rim",
    "graft_free": "Free levels",
    "graft_pixel": "Fixed pixels",
    "graft_static": "No relocation",
    "fiber": "Whole section",
    "graft_all": "Fixed surroundings",
    "graft_drift": "No reverse correction",
    "graft_post": "Post hoc lift",
    "graft_crop": "Local centring",
    "graft_w4": "Width 4",
    "graft_w16": "Width 16",
    "layout_b0": "Copy, uniform",
    "graft_b0": "RimLift, uniform",
    "layout_x1": "Copy, original load",
    "graft_x1": "RimLift, original load",
    "layout_x4": "Copy",
    "wide_x4": "Wide copy",
    "redraw_x4": "Redraw",
    "graft_x4": "RimLift",
}
READERS = {
    "u": "U-Net",
    "native": "Native grid",
    "long": "2,000 steps",
    "fade": "Fading mix",
    "res": "Residual U-Net",
    "mobile": "LR-ASPP",
}
MEASURES = {
    "join": "Step 2",
    "kink": "Midpoint",
    "outer": "Steps 3--8",
    "distal": "Steps 9--16",
    "gray": "Oil levels",
    "faces_tv": "Triples",
    "rho_mae": r"Fluid \(\rho\)",
    "tube_mae": "Band mean",
}
NA = r"\textemdash"


def cells(r, keys, d=2):
    return [num(r[k], d) for k in keys.split()]


def close(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-8), (x, y)


def index(values, cols):
    keys = cols.split()
    m = {tuple(r[k] for k in keys): r for r in values}
    assert len(m) == len(values), cols
    return m


def pvalue(p):
    if not p:
        return NA
    v = float(p)
    assert 0 <= v <= 1
    if v < 0.001:
        return r"\(<0.001\)"
    if 0.0495 <= v <= 0.0505:
        return num(v, 5)
    return num(v, 3)


def interval(r, precision=2, prefix=""):
    if prefix + "lo" not in r:
        return NA
    return (
        "["
        + num(r[prefix + "lo"], precision)
        + ", "
        + num(r[prefix + "hi"], precision)
        + "]"
    )


class Results:
    def __init__(self, path, out, proof=False):
        self.path = path
        self.out = out
        self.proof = proof
        cfg = json.loads((path / "run.json").read_text(encoding="utf8"))
        assert cfg["final"] and cfg["partial"] == proof
        lock = json.loads((BASE / "code" / "lock.json").read_text(encoding="utf8"))
        assert cfg["recipe"] == lock["recipe"]
        assert cfg["recipe"]["main"]["method"] == "graft"
        if proof and out.resolve() in (
            (BASE.parent / "paper" / "tab").resolve(),
            (BASE / "derived" / "tab").resolve(),
        ):
            raise ValueError("use a scratch directory for proofs")
        self.strata = index(rows(path, "summary"), "design n reader arm unit")
        self.c = index(rows(path, "contrasts"), "family arm")
        for r in self.strata.values():
            n, N = int(r["draws"]), int(r["planned"])
            assert n == N or (proof and 0 < n <= N)
            close(
                float(r["error_presence"]) + float(r["error_wrong"]) + float(r["oil5"]),
                100,
            )
        if not proof:
            sizes = {d["name"]: len(d["contrasts"]) for d in cfg["recipe"]["families"]}
            sizes["diagnostic"] = len(cfg["recipe"]["secondary"]["diagnostic"])
            assert Counter(k for k, a in self.c) == sizes
        for r in self.c.values():
            close(float(r["score"]) - float(r["control"]), r["mean"])
            assert proof or int(r["planned"]) == int(r["n"])

    def result(self, arm, design="primary", unit="mean", n=4, reader="u"):
        return self.strata[design, str(n), reader, arm, unit]

    def ready(self, design, n=4, reader="u"):
        return (design, str(n), reader, "graft", "mean") in self.strata

    def p(self, f, a, sign=False):
        return pvalue(self.c[f, a].get("sign_p_holm" if sign else "p_holm"))

    def effect(self, f, a, precision=2):
        r = self.c[f, a]
        return num(r["mean"], precision, True), interval(r, precision), self.p(f, a)

    def primary(self):
        t = Table(8)
        interval_table = Table(8)
        for a in MAIN:
            r = self.result(a)
            by = [self.result(a, unit=k)["oil5"] for k in CORES]
            close(st.mean(map(float, by)), r["oil5"])
            t.row(
                DISPLAY[a],
                *map(num, by),
                num(r["oil5"]),
                *cells(r, "oil f1_macro all8"),
            )
        t.save("primary", self.out, 6)
        for i, name in enumerate(("typing", "oil", "profiles")):
            if i:
                interval_table.rule()
            interval_table.group(("Oil-type mIoU", "Merged oil IoU", "Profile F1")[i])
            for a in MAIN[:-1]:
                r = self.c[name, a]
                close(r["control"], self.result(a)[r["metric"]])
                close(r["score"], self.result("graft")[r["metric"]])
                win = NA if self.proof else f"{r['win']}/{r['loss']}"
                interval_table.row(
                    DISPLAY[a],
                    num(r["mean"], 2, True),
                    NA if self.proof else num(r["sd"]),
                    interval(r),
                    interval(r, prefix="boot"),
                    self.p(name, a),
                    win,
                    self.p(name, a, True),
                )
        interval_table.save("intervals", self.out, 15)

    def kinds(self):
        t = Table(8)
        s = Table(9)
        for j, c in enumerate(CORES):
            if j:
                t.rule()
            for i, a in enumerate(MAIN):
                r = self.result(a, unit=c)
                close(st.mean(float(r["iou_" + k]) for k in TYPES), r["oil5"])
                t.row(
                    NAMES[c] if i == 0 else "",
                    DISPLAY[a],
                    *(num(r["iou_" + k]) for k in TYPES),
                    num(r["f1_macro"]),
                )
        t.save("type_iou", self.out, 18)
        for a in MAIN:
            r = self.result(a)
            s.row(
                DISPLAY[a],
                *cells(
                    r,
                    "error_miss error_extra error_wrong error_all_first error_all_second error_all_beyond profile_tv abs_fluid_pp",
                ),
            )
            close(
                sum(float(r["error_all_" + k]) for k in ("first", "second", "beyond")),
                100 - float(r["oil5"]),
            )
        s.save("composition", self.out, 6)
        t = Table(7)
        for j, c in enumerate(CORES):
            if j:
                t.rule()
            for i, a in enumerate(MAIN):
                r = self.result(a, unit=c)
                t.row(
                    NAMES[c] if not i else "",
                    DISPLAY[a],
                    *cells(r, "oil type_accuracy profile_tv fluid_pp abs_fluid_pp"),
                )
        t.save("areas", self.out, 18)

    def depth(self):
        data = rows(self.path, "depth")
        idx = index(data, "source arm quarter")
        t = Table(8)
        for j, c in enumerate(CORES):
            if j:
                t.rule()
            for q in range(1, 5):
                ins = [idx[c, a, str(q)] for a in MAIN]
                r = ins[0]
                assert all(int(d["draws"]) == 60 or self.proof for d in ins)
                t.row(
                    NAMES[c] if q == 1 else "",
                    r["lower"] + "--" + r["upper"],
                    *(num(v["oil5"]) for v in ins),
                )
        t.save("depth", self.out, 12)

    def image(self):
        t = Table(9)
        s = Table(7)
        for j, c in enumerate((*CORES, "mean")):
            if j:
                t.rule()
            for i, a in enumerate(FOUR):
                r = self.result(a, unit=c)
                t.row(
                    (NAMES.get(c, "Mean") if i == 0 else ""),
                    DISPLAY[a],
                    *cells(r, "first join outer distal kink gray rho_mae", 4),
                )
        t.save("distance", self.out, 16)
        for k, f in enumerate(("join", "outer")):
            if k:
                s.rule()
            s.group(("Step 2", "Steps 3--8")[k])
            for a in FOUR[:-1]:
                r = self.c[f, a]
                close(r["control"], self.result(a)[r["metric"]])
                s.row(
                    DISPLAY[a],
                    *cells(r, "control score", 4),
                    *self.effect(f, a, 4),
                    self.p(f, a, True),
                )
        s.save("junction", self.out, 6)

    def ancillary(self):
        t = Table(7)
        t.group("Six main methods on the same draws")
        for a in MAIN + EXTRA:
            if a in ("balance", "cutmix", "attenuate", "epsilon"):
                t.rule()
                t.group(
                    {
                        "balance": "Changing the sampling rule or transforms",
                        "cutmix": "Mixing and object transfer",
                        "attenuate": "Changing the paste boundary",
                        "epsilon": "Diffusion generators",
                    }[a]
                )
            r = self.result(a, "alternatives")
            effect = (NA,) * 3 if a in MAIN else self.effect("alternatives", a)
            if a not in MAIN:
                close(self.c["alternatives", a]["control"], r["oil5"])
            t.row(DISPLAY[a], *cells(r, "oil5 oil f1_macro"), *effect)
        t.save("alternatives", self.out, 22)
        t = Table(8)
        for j, c in enumerate((*CORES, "mean")):
            if j:
                t.rule()
            for i, (k, a) in enumerate(
                [
                    ("Measured", "d4"),
                    ("Balanced", "balance"),
                    ("Additive", "additive"),
                    ("Rearranged", "graft"),
                ]
            ):
                r = self.result(a, "alternatives", unit=c)
                total = sum(
                    float(r["seen_" + q]) for q in (*TYPES, "water", "rock", "exterior")
                )
                close(total, 6 * 160**2 * 900)
                counts = [100 * float(r["seen_" + q]) / total for q in TYPES]
                close(sum(counts), r["seen_oil_pct"])
                t.row(
                    (NAMES.get(c, "Mean") if not i else ""),
                    k,
                    *(num(z, 3) for z in counts),
                    num(sum(counts), 3),
                )
        t.save("exposure", self.out, 16)

    def mechanism(self):
        t = Table(7)
        for a in (*VAR, "graft"):
            if a in ("graft_free", "graft"):
                t.rule()
            r = self.result(a, "mechanism")
            effect = (NA,) * 3 if a == "graft" else self.effect("mechanisms", a)
            if a != "graft":
                close(self.c["mechanisms", a]["control"], r["oil5"])
            t.row(DISPLAY[a], *cells(r, "oil5 oil f1_macro"), *effect)
        t.save("mechanism", self.out, 11)
        w = Table(7)
        for a in DIAG:
            r = self.c["diagnostic", a]
            m = r["metric"]
            digits = 3 if m == "faces_tv" else 4
            close(self.result(a, "mechanism")[m], r["control"])
            close(self.result("graft", "mechanism")[m], r["score"])
            w.row(
                DISPLAY[a],
                MEASURES[m],
                *cells(r, "control score", digits),
                *self.effect("diagnostic", a, digits),
            )
        w.save("diagnostics", self.out, 10)
        s = Table(8)
        for a in (*VAR, "graft"):
            if a in ("graft_free", "graft"):
                s.rule()
            r = self.result(a, "mechanism")
            s.row(
                DISPLAY[a],
                *cells(r, "first join outer kink gray rho_mae", 4),
                num(r["faces_tv"], 2),
            )
        s.save("physical", self.out, 11)

    def density(self):
        t = Table(7)
        for n in (2, 4):
            if n == 4:
                t.rule()
            t.group(
                "Twice the host oil area" if n == 2 else "Four times the host oil area"
            )
            for a in FOUR:
                key = a if n == 2 else a + "_x4"
                r = self.result(key, "load")
                effect = (
                    (NA,) * 3 if n == 2 or a == "graft" else self.effect("stress", key)
                )
                if n == 4 and a != "graft":
                    close(self.c["stress", key]["control"], r["oil5"])
                t.row(DISPLAY[key], *cells(r, "oil5 oil f1_macro"), *effect)
        t.save("load", self.out, 8)
        names = [
            ("Target equal to host", ("layout_x1", "graft_x1")),
            ("Target twice the host", ("layout", "graft")),
            ("Target four times the host", ("layout_x4", "graft_x4")),
            ("Uniform profile sampling", ("layout_b0", "graft_b0")),
        ]
        t = Table(8)
        for k, (v, arms) in enumerate(names):
            if k:
                t.rule()
            for i, a in enumerate(arms):
                r = self.result(a, "tuning")
                method = "Copy" if a.startswith("layout") else "RimLift"
                t.row(
                    v if not i else "",
                    method,
                    *cells(r, "oil5 f1_macro"),
                    *cells(r, "oil_factor seen_oil_pct", 3),
                    *cells(r, "join outer", 4),
                )
        t.save("tuning", self.out, 8)
        w = Table(8)
        for a in ["graft_w4", "graft", "graft_w16", "graft_crop"]:
            r = self.result(a, "tuning")
            weight = float(r["editable_share"])
            close(weight + float(r["host_share"]), 1)
            w.row(
                DISPLAY[a],
                num(weight * 100, 1),
                *cells(r, "oil5 oil f1_macro"),
                *cells(r, "first join outer", 4),
            )
        w.save("crop", self.out, 4)

    def generality(self):
        t = Table(8)
        for condition, labels, reader, note in [
            *(("labels", n, "u", str(n)) for n in (1, 2, 4, 8, 16)),
            *(("reader", 4, v, READERS[v]) for v in READERS if v != "u"),
        ]:
            if labels == 1:
                t.group("Labelled sections per support")
            if reader == "native":
                t.rule()
                t.group("Segmenters and schedules with four sections")

            def val(arm, key):
                if reader == "fade" and arm == "d4":
                    return NA
                return num(self.result(arm, condition, n=labels, reader=reader)[key])

            full = self.result("graft", condition, n=labels, reader=reader)
            copy = self.result("layout", condition, n=labels, reader=reader)
            t.row(
                note,
                *(val(arm, key) for key in ("oil5", "oil") for arm in THREE),
                num(float(full["f1_macro"]) - float(copy["f1_macro"]), 2, True),
            )
        t.save("readers", self.out, 10)
        cases = Table(9)
        # Each block supplies nested sets; use raw paired changes, not
        # the variance of per-arm means, to describe across-draw spread.
        panel = {
            (int(r["n"]), r["arm"], r["source"], int(r["block"])): float(r["oil5"])
            for r in rows(self.path, "scores")
            if r["reader"] == "u" and r["mode"] == "same"
        }
        for c in CORES:
            vals = [
                float(self.result(m, "labels", c, n)["oil5"])
                for n in (4, 16)
                for m in THREE
            ]
            n4 = int(self.result("graft", "labels", c, 4)["draws"])
            n16 = int(self.result("d4", "labels", c, 16)["draws"])
            paired = [
                panel[4, "graft", c, b] - panel[16, "d4", c, b]
                for b in range(min(n4, n16))
            ]
            if n4 == n16:
                close(st.mean(paired), vals[2] - vals[3])
            else:
                assert self.proof
            cases.row(
                NAMES[c],
                *(num(v) for v in vals),
                num(vals[2] - vals[3], 2, True),
                num(st.stdev(paired)) if n4 == n16 and n4 > 1 else NA,
            )
        cases.save("label_cases", self.out, 3)

    def repeatability(self):
        # Values refer to exactly the same auxiliary oil masks at each setting.
        cache = {
            (int(r["n"]), r["reader"], r["source"], int(r["block"]), r["arm"]): float(
                r["oil5"]
            )
            for r in rows(self.path, "scores")
            if r["mode"] == "same"
            and int(r["block"]) < 8
            and r["arm"] in ("layout", "graft")
        }
        t = Table(8)
        for n, reader, label in [
            *(
                (n, "u", str(n) + (" section" if n == 1 else " sections"))
                for n in (1, 2, 4, 8, 16)
            ),
            *((4, v, READERS[v]) for v in READERS if v != "u"),
        ]:
            if reader == "native":
                t.rule()
            design = "labels" if reader == "u" else "reader"
            scores = [
                self.result(a, design, n=n, reader=reader) for a in ("graft", "layout")
            ]
            a, b = scores
            size = int(a["draws"])
            assert size == int(b["draws"]) and (self.proof or size == 8)
            paired = [
                [
                    cache[n, reader, c, j, "graft"] - cache[n, reader, c, j, "layout"]
                    for j in range(size)
                ]
                for c in CORES
            ]
            pooled = [st.mean(v) for v in zip(*paired, strict=True)]
            close(st.mean(pooled), float(a["oil5"]) - float(b["oil5"]))
            t.row(
                label,
                *(
                    v
                    for vals in paired
                    for v in (
                        num(st.mean(vals), 2, True),
                        num(st.stdev(vals)) if size > 1 else NA,
                    )
                ),
                str(sum(v > 0 for v in pooled)) + "/" + str(size),
            )
        t.save("augmentation_effects", self.out, 10)

    def run(self):
        for v, functions in [
            ("primary", (self.primary, self.kinds, self.depth, self.image)),
            ("alternatives", (self.ancillary,)),
            ("mechanism", (self.mechanism,)),
            ("load", (self.density,)),
        ]:
            if self.proof and (
                not self.ready(v) or (v == "load" and not self.ready("tuning"))
            ):
                continue
            for f in functions:
                f()
        if not self.proof or (
            all(self.ready("labels", n) for n in (1, 2, 4, 8, 16))
            and all(self.ready("reader", reader=v) for v in READERS)
        ):
            self.generality()
            self.repeatability()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, default=BASE / "derived" / "tab")
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    Results(args.tables, args.out, args.preview).run()
