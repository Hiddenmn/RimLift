"""Optional coverage and feasibility check using only support-region data.

Outputs describe the sampling design, donor library and random windows seen
when fitting the generator. Reuses only indices, never evaluation results.
"""

from __future__ import annotations
import sys
from pathlib import Path
import csv
import argparse
import os
import numpy as np
from numba import njit
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import cohort
import learner
import corpus
import layout
import bridge
import storefront as st


@njit
def parts(tape, lab, sizes, dim):
    # One entry per visible group, not per pixel. Also retain the visible
    # fraction and counts of oil sites separately for partially seen groups.
    matches = 0
    truncated = 0
    partial = 0
    pixels = 0
    incomplete = 0
    variance = 0.0
    obs = np.zeros(len(sizes), np.int32)
    active = np.empty(len(sizes), np.int32)
    for step in range(tape.shape[0]):
        for index in range(tape.shape[2]):
            offset, a, b = tape[step, :, index]
            count = 0
            for i in range(dim):
                for j in range(dim):
                    k = lab[offset + a * i + b * j]
                    if k > 0:
                        if obs[k] == 0:
                            active[count] = k
                            count += 1
                        obs[k] += 1
            if count == 0:
                continue
            matches += count
            any_part = False
            for i in range(count):
                k = active[i]
                m = obs[k]
                n = sizes[k]
                assert 1 <= m <= n
                pixels += m
                if m < n:
                    partial += 1
                    incomplete += m
                    any_part = True
                    variance += 1.0 - m / n
                obs[k] = 0
            truncated += any_part
    return matches, partial, variance, pixels, incomplete, truncated


def sample(e, steps, measure):
    t = corpus.support(e)
    lib = layout.bodies(t, minimum=2)
    assert lib and all((p.y >= 3).any() for p in t)
    scale = learner.estimate(t)
    count = np.bincount([a.k for a in lib], minlength=8)
    areas = np.bincount([a.k for a in lib], weights=[a.area for a in lib], minlength=8)
    total = sum(np.bincount(q.y.ravel(), minlength=8) for q in t)
    assert np.all(areas <= total)
    row = dict(
        episode=e.key,
        core=e.core,
        draw=e.draw,
        n=e.labels,
        eligible=len(lib),
        oil=int(total[3:].sum()),
        retained=int(areas.sum()),
        polarity=scale.polarity,
        **{"count_" + k: int(v) for k, v in zip(corpus.NAMES[3:], count[3:])},
        **{"area_" + k: int(v) for k, v in zip(corpus.NAMES[3:], areas[3:])},
        **{"all_" + k: int(v) for k, v in zip(corpus.NAMES[3:], total[3:])},
    )
    if measure and e.labels == 4:
        top = 0
        ids = []
        for r in t:
            oil = r.y >= 3
            n, l = bridge.tube(oil, 2)
            ids.append(np.where(oil, l + top, 0).ravel())
            top += n - 1
        cr = learner.Crops([(r.x, r.y) for r in t], 8, 96, device="cpu")
        tape = cr.schedule(e.seed + 54346, steps, len(t), "only").numpy()
        v = np.concatenate(ids)
        obs, cut, s, allp, frag, ncuts = parts(tape, v, np.bincount(v), 96)
        row.update(
            windows=8 * steps,
            cut_windows=ncuts,
            band_visits=obs,
            partial_visits=cut,
            missing_variance=s,
            seen=allp,
            seen_partial=frag,
        )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--recipe",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "code" / "recipe.json",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", action="store_true")
    p.add_argument("--max-blocks", type=int, default=9999)
    a = p.parse_args()
    os.environ["ROCK_CT"] = str(a.root.resolve())
    cv2.setNumThreads(1)
    recipe = st.read(a.recipe)
    req = {
        (n, i, c)
        for g in recipe["groups"]
        for n in g["n"]
        for i in range(g.get("start", 0), min(a.max_blocks, g["stop"]))
        for c in g.get("cores", cohort.CORES)
    }
    rows = []
    for j, (n, i, c) in enumerate(sorted(req)):
        row = sample(cohort.episode(c, i, n), recipe["supply"]["joint_steps"], a.parts)
        rows.append(row)
        if (j + 1) % 40 == 0:
            print(j + 1, "of", len(req))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(
        len(rows), "sets, minimum eligible profiles:", min(v["eligible"] for v in rows)
    )


if __name__ == "__main__":
    main()
