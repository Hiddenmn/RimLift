r"""Numerical rows for the editable tables of the article and the supplement.

No fitted number is stored here. Row fragments use \input in the article.
The files can also be opened as plain text with one row per line.
"""

from __future__ import annotations

import argparse
from csv import DictReader
from pathlib import Path
import math
import re

BASE = Path(__file__).resolve().parents[1]
NAMES = {
    "P": "Pak",
    "B": "Bentheimer",
    "W": "Ketton",
    "A": "Pak Oil",
    "N6": "NPI-006",
    "N12": "NPI-012",
    "WM": "WF1 middle",
}
TYPES = ("film", "corner", "droplet", "column", "cluster")
LABELS = ("Film", "Corner", "Droplet", "Column", "Cluster")
CORES = "PBW"


def num(x, d=2, sign=False):
    """Correct for rounded negative zero. Use a mathematical rather than hyphen minus."""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(x)
    r = f"{v:.{d}f}"
    if float(r) == 0:
        return r.lstrip("-")
    if r[0] == "-":
        return r"\(-\)" + r[1:]
    return r"\(+\)" + r if sign else r


def rows(root, file):
    with (root / (file + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


class Table:
    """Check column counts; never pass a raw CSV text field to TeX."""

    def __init__(self, width):
        self.width = width
        self.tex = []
        self.n = 0

    def row(self, *cells):
        assert len(cells) == self.width
        items = list(map(str, cells))
        assert all(len(s) < 165 and not re.search(r"[\n&]|(?<!\\)%", s) for s in items)
        self.tex.append(" & ".join(items) + r" \\")
        self.n += 1

    def rule(self):
        self.tex.append(r"\midrule")

    def group(self, name):
        assert re.fullmatch(r"[\w :.,()/+-]+", name)
        self.tex.append(
            r"\multicolumn{" + str(self.width) + r"}{l}{\emph{" + name + r"}} \\"
        )

    def save(self, name, out, n):
        assert len(self.tex) > 0 and self.n == n
        out.mkdir(parents=True, exist_ok=True)
        (out / (name + ".tex")).write_text(
            "\n".join(self.tex) + "\n", encoding="utf-8", newline="\n"
        )
        print(name, self.n, "rows")


def scans(root, out):
    key = {(s["role"], s["scan"]): s for s in rows(root, "stacks")}
    t = Table(8)
    u = Table(7)
    for j, (role, keys) in enumerate(
        [
            ("support", CORES),
            ("evaluation", CORES),
        ]
    ):
        if j:
            t.rule()
            u.rule()
        for c in keys:
            r = key[role, c]
            name = NAMES[c]
            if c == "P":
                name += " WI"
            if c == "W":
                name += " base"
            tag = "Pool" if j == 0 else "Test"
            assert int(r["n"]) == (400 if j == 0 else 56)
            edge = (
                100
                * int(r["faces_rock"])
                / (int(r["faces_rock"]) + int(r["faces_water"]))
            )
            assert math.isclose(edge, float(r["pct_face_rock"]))
            t.row(
                tag,
                name,
                r["n"],
                *(num(r["median_" + s], 0) for s in ("rock", "water", "oil")),
                num(r["pct_fluid"]),
                num(edge),
            )
            shares = [100 * int(r[k]) / int(r["oil"]) for k in TYPES]
            assert math.isclose(sum(shares), 100.0)
            u.row(tag, name, *(num(x, 2) for x in shares))
    t.save("stacks", out, 6)
    u.save("types", out, 6)


def layouts(root, out):
    sampling = {k["source"]: k for k in rows(root, "sampling")}
    t = Table(8)
    w = Table(6)
    u = Table(7)
    for i, c in enumerate(CORES):
        a = sampling[c]
        assert int(a["templates"]) == 480 and int(a["windows"]) == 720000
        assert int(a["layouts_reaching_target"]) == int(a["templates"])
        t.row(
            NAMES[c],
            num(a["profiles_per_draw"], 1),
            num(a["retained_pct"], 2),
            num(a["used_pct"], 2),
            num(a["occurrences_per_draw"], 1),
            num(a["multiplicity"], 3),
            num(a["moved_pct"], 1),
            num(a["pooled_area"], 1),
        )
        w.row(
            NAMES[c],
            num(a["visits"], 0),
            *(
                num(a[k], 1)
                for k in ["partial_windows", "partial_bands", "partial_pixels"]
            ),
            num(a["noise_w2_sq"], 3),
        )
        if i:
            u.rule()
        data = {x["profile"]: x for x in rows(root, "retention") if x["source"] == c}
        for j, (key, label) in enumerate(zip(TYPES, LABELS, strict=True)):
            b = data[key]
            u.row(
                NAMES[c] if j == 0 else "",
                label,
                num(b["retention"], 2),
                num(b["support_pct"]),
                num(b["layout_pct"]),
                num(b["frequency_per_pixel"]),
                b["max_reuse"],
            )
    t.save("layouts", out, 3)
    w.save("windows", out, 3)
    u.save("retention", out, 15)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, default=BASE / "derived" / "tab")
    a = p.parse_args()
    scans(a.tables, a.out)
    layouts(a.tables, a.out)


if __name__ == "__main__":
    main()
