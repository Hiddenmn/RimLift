"""Recreate the support list and validate it without reading a scan."""

from __future__ import annotations
from collections import Counter
from itertools import combinations
import argparse
import numpy as np
from metrics import BASE, write_csv
from verify_tables import check_lock, load_csv, expansion
import cohort


def inventory():
    frozen = check_lock()
    src = BASE / "code"
    pixels = load_csv(src / "pixels.csv")
    expected = {(c, z) for c in cohort.CORES for z in range(cohort.START, cohort.END)}
    target = {(c, z) for c in cohort.SCANS for z in cohort.scan_test(c)}
    assert len(pixels) == len(expected) + len(target) == 1424
    assert Counter((r["scan"], int(r["z"])) for r in pixels) == Counter(
        expected | target
    )
    assert len({r["ct_sha256"] for r in pixels}) == len(pixels)
    assert all(
        (r["role"] == "support") == ((r["scan"], int(r["z"])) in expected)
        for r in pixels
    )
    grid = expansion(frozen)
    assert len(grid) == frozen["steps"]
    matches = []
    for key, e in sorted(frozen["spec"]["training"].items()):
        b = cohort.episode(e["core"], e["draw"], len(e["support"]))
        assert b.key == key and b.seed == e["seed"] and list(b.support) == e["support"]
        matches.append(b)
    assert len(matches) == frozen["episodes"]
    profile_counts = {
        i["episode"]: i for i in load_csv(BASE / "results" / "support_profiles.csv")
    }
    assert set(profile_counts) == {e.key for e in matches}
    results = []
    for c in cohort.CORES:
        for n in [1, 2, 4, 8, 16]:
            subset = [v for v in matches if v.core == c and v.labels == n]
            size = 60 if n == 4 else 8
            assert sorted(r.draw for r in subset) == list(range(size))
            counts = Counter(z for e in subset for z in e.support)
            assert set((c, z) for z in counts).issubset(expected)
            hit = np.array(
                [
                    len(set(a.support) & set(b.support))
                    for a, b in combinations(subset, 2)
                ]
            )
            k = [int(profile_counts[v.key]["eligible"]) for v in subset]
            d = min(abs(z - u) for z in counts for u in cohort.scan_test(c))
            results.append(
                dict(
                    scan=c,
                    n=n,
                    draws=size,
                    used=len(counts),
                    max_appearances=max(counts.values()),
                    draw_pairs=len(hit),
                    share_any=int((hit > 0).sum()),
                    shared_sections=int(hit.sum()),
                    max_overlap=int(hit.max()),
                    min_separation=d,
                    min_donors=min(k),
                    max_donors=max(k),
                )
            )
            if n == 4:
                print(
                    c,
                    len(counts),
                    "distinct support sections,",
                    len(hit),
                    "pairs,",
                    int((hit > 0).sum()),
                    "sharing any section; minimum gap",
                    d,
                    "eligible",
                    min(k),
                    max(k),
                )
    text = cohort.support_table(
        sorted(matches, key=lambda t: (t.draw, cohort.CORES.index(t.core), t.labels))
    )
    return text, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="export support lists instead of checking the released copies",
    )
    args = parser.parse_args()
    s, r = inventory()
    path = BASE / "code" / "supports.csv"
    out = BASE / "results" / "coverage.csv"
    if args.write:
        path.write_text(s, encoding="utf8", newline="\n")
        write_csv(out, r)
    assert path.read_text(encoding="utf8") == s
    assert load_csv(out) == [{k: str(z) for k, z in d.items()} for d in r]
    print("All supports and native-plane indices match.")
