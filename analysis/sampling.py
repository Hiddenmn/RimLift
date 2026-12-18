"""Aggregate the fixed sampling scheme and describe the source of each oil label."""

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from metrics import BASE, TYPES, LABELS, write_csv
from verify_tables import check_lock
import cohort


def read(folder, name):
    return pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")


def validate_sampling(folder, sup, lay, planes):
    ep = check_lock()["spec"]["training"]
    assert len(ep) == len(sup) == len(set(sup.episode))
    z = planes[planes.role == "support"].set_index(["scan", "z"])
    for rec in sup.itertuples():
        keys = ep[rec.episode]
        slices = keys["support"]
        assert (
            rec.draw == keys["draw"]
            and rec.core == keys["core"]
            and rec.n == len(slices)
        )
        areas = z.loc[[(rec.core, i) for i in slices], list(TYPES)].sum()
        assert areas.sum() == rec.oil
        for k in TYPES:
            assert areas[k] == getattr(rec, "all_" + k)
    assert len(lay) == 180
    assert set(lay.episode) == set(sup[sup.n == 4].episode)
    ref = sup.set_index("episode")
    for t in lay.itertuples():
        assert t.host_oil == ref.loc[t.episode, "oil"]
        assert t.eligible == ref.loc[t.episode, "eligible"]
    # Verify all 1,424 consecutive and strided inputs independently of methods.
    stacks = read(folder, "stacks")
    assert len(stacks) == 10 and len(planes) == 1424
    assert not planes.duplicated(["scan", "z"]).any()
    for t in stacks.itertuples():
        sub = planes[(planes.scan == t.scan) & (planes.role == t.role)]
        assert sorted(sub.z) == list(range(t.first, t.last + 1, t.stride))
        assert len(sub) == t.n
        for label in [*LABELS, "faces_rock", "faces_water", "faces_exterior"]:
            assert sub[label].sum() == getattr(t, label)
        assert (
            t.oil == sub[list(TYPES)].sum().sum()
            and t.field == sub[list(LABELS[1:])].sum().sum()
        )


def validate_fits(folder, study, partial=False):
    scores = read(study, "scores")
    planes = read(folder, "section_truth")
    fits = read(study, "fits")
    schedule = check_lock()["spec"]["training"]
    indexes = planes[planes.role == "support"].set_index(["scan", "z"])
    # A support can recur with a new seed (Ketton, one label, draws 6 and 8).
    # Verify every scheduled episode, not just every distinct set of CT files.
    episode_ids = fits.item.str.partition("/")[0]
    inventory = fits.groupby(episode_ids)["training_digest"].nunique(dropna=False)
    assert (inventory == 1).all()
    if not partial:
        assert set(inventory.index) == set(schedule)
    f = fits[~episode_ids.duplicated()]
    for row in f.itertuples():
        episode = schedule[row.item.split("/")[0]]
        t = indexes.loc[
            [(row.source, i) for i in episode["support"]], list(LABELS)
        ].sum()
        np.testing.assert_array_equal(t, [getattr(row, "support_" + k) for k in LABELS])
    with np.load(study / "counts.npz", allow_pickle=False) as file:
        a = file["sections"]
    for row in scores.drop_duplicates("scan").itertuples():
        t = planes[
            (planes.role == "evaluation") & (planes.scan == row.scan)
        ].sort_values("z")
        pred = a[row.start : row.start + row.planes]
        np.testing.assert_array_equal(pred[:, 0], t.z)
        np.testing.assert_array_equal(
            pred[:, 1:65].reshape(-1, 8, 8).sum(2), t[list(LABELS)].to_numpy()
        )
    print("Verified observed labels against fit and evaluation counts.")


def summarize(folder):
    sup = read(folder, "support_profiles")
    lay = read(folder, "layout_id")
    templates = read(folder, "templates")
    donors = read(folder, "donors")
    planes = read(folder, "section_truth")
    validate_sampling(folder, sup, lay, planes)
    res = []
    types = []
    budgets = []
    for k in cohort.CORES:
        v = lay[lay.source == k]
        u = templates[templates.source == k]
        d = donors[donors.source == k]
        group = sup[sup.core == k]
        s = group[group.n == 4]
        assert len(s) == len(v) == 60
        assert len(u) == 8 * len(s)
        # Ratios here are pooled counts. Per-fit oil_factor in fits.csv is not a ratio of pooled counts.
        res.append(
            dict(
                source=k,
                draws=len(v),
                templates=len(u),
                profiles=s.eligible.sum(),
                profiles_per_draw=s.eligible.mean(),
                profiles_min=s.eligible.min(),
                profiles_max=s.eligible.max(),
                distinct_per_draw=v.distinct.mean(),
                occurrences_per_draw=v.placements.mean(),
                used_pct=100 * v.distinct.sum() / v.eligible.sum(),
                retained_pct=100 * s.retained.sum() / s.oil.sum(),
                layouts_reaching_target=int((u.oil >= 2 * u.before).sum()),
                multiplicity=u.oil.sum() / u.before.sum(),
                moved_pct=100 * u.moved_onto.sum() / u.oil.sum(),
                groups=u.groups.sum(),
                merged=u.merged.sum(),
                pooled_bands=100 * u.merged.sum() / u.groups.sum(),
                pooled_instances=100 * u.in_merged.sum() / u.components.sum(),
                pooled_area=100 * u.oil_merged.sum() / u.oil.sum(),
                ct_edit=100 * u.edit.sum() / u.pixels.sum(),
                mask_free=100 * u.free.sum() / u.specimen.sum(),
                contact_rock=100
                * u.contact_rock.sum()
                / (u.contact_rock.sum() + u.contact_water.sum()),
                visits=int(s.band_visits.sum()),
                partial=int(s.partial_visits.sum()),
                cut_windows=int(s.cut_windows.sum()),
                windows=int(s.windows.sum()),
                occurrences=int(s.seen.sum()),
                incomplete=int(s.seen_partial.sum()),
                partial_bands=100 * s.partial_visits.sum() / s.band_visits.sum(),
                partial_pixels=100 * s.seen_partial.sum() / s.seen.sum(),
                partial_windows=100 * s.cut_windows.sum() / s.windows.sum(),
                noise_w2_sq=s.missing_variance.sum() / s.windows.sum(),
            )
        )
        for name in TYPES:
            a = s["area_" + name]
            b = s["all_" + name]
            e = d[d.profile == name]
            assert e.source_pixels.sum() == a.sum()
            assert e.placed_pixels.sum() == u[name].sum()
            assert e.profiles.sum() == s["count_" + name].sum()
            types.append(
                dict(
                    source=k,
                    profile=name,
                    support=int(b.sum()),
                    eligible=int(a.sum()),
                    in_templates=u[name].sum(),
                    retention=100 * a.sum() / b.sum(),
                    support_pct=100 * b.sum() / s.oil.sum(),
                    layout_pct=100 * u[name].sum() / u.oil.sum(),
                    frequency_per_pixel=u[name].sum() / a.sum(),
                    profiles=e.profiles.sum(),
                    used=e.used.sum(),
                    placements=e.placements.sum(),
                    grouped=e.placed_in_groups.sum(),
                    max_reuse=e.largest_reuse.max(),
                )
            )
        for n in [1, 2, 4, 8, 16]:
            sub = group[group.n == n]
            amounts = sub[["count_" + name for name in TYPES]]
            budgets.append(
                dict(
                    source=k,
                    n=n,
                    draws=len(sub),
                    min_count=sub.eligible.min(),
                    complete=int((amounts > 0).all(axis=1).sum()),
                    **{name: int((sub["count_" + name] == 0).sum()) for name in TYPES},
                )
            )
    write_csv(folder / "sampling.csv", res)
    write_csv(folder / "retention.csv", types)
    write_csv(folder / "libraries.csv", budgets)
    print(
        "Verified sampling summaries across",
        len(sup),
        "supports and",
        len(templates),
        "four-label layouts.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=BASE / "results")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    summarize(args.tables)
    if args.check:
        validate_fits(args.tables, args.check, args.partial)
