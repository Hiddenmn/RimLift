"""Exact decomposition of 100 - oil-type mIoU into four kinds of disagreement.

Appearance and label errors do not necessarily have a common cause. These
terms add exactly, with no fit, approximation or ordering of counterfactuals.
"""

import numpy as np


def disagreement(zones):
    # axes: distance stratum in the reference, reference class, predicted class
    zones = np.asarray(zones, dtype=np.float64)
    if (zones < 0).any() or zones.shape != (3, 8, 8):
        raise ValueError("expected three nonnegative 8-by-8 matrices")
    cm = zones.sum(0)
    use = cm[3:, :].sum(1) > 0
    union = (cm.sum(0) + cm.sum(1) - np.diag(cm))[3:]
    if not use.any():
        raise ValueError("no reference oil")

    def part(a):
        return 100 * np.mean(a[..., use] / union[use], axis=-1)

    right = np.diagonal(zones[:, 3:, 3:], axis1=1, axis2=2)
    miss = part(zones[:, 3:, :3].sum(axis=2))
    extra = part(zones[:, :3, 3:].sum(axis=1))
    outtype = part(zones[:, 3:, 3:].sum(2) - right)
    intype = part(zones[:, 3:, 3:].sum(1) - right)
    q = part(right.sum(0))
    whole = miss + extra + outtype + intype
    if abs(q + whole.sum() - 100) > 1.0e-9:
        raise ValueError("error partition does not sum to 100")
    result = {
        "error_miss": miss.sum(),
        "error_extra": extra.sum(),
        "error_wrong": outtype.sum() + intype.sum(),
        "error_presence": miss.sum() + extra.sum(),
    }
    for label, row in [
        ("miss", miss),
        ("extra", extra),
        ("type", outtype + intype),
        ("all", whole),
    ]:
        for i, t in enumerate(["first", "second", "beyond"]):
            result[f"error_{label}_{t}"] = row[i]
    for g, counts in zip(("first", "second", "beyond"), zones):
        pos = counts[3:, :].sum()
        neg = counts[1:3, :].sum()
        tp = counts[3:, 3:].sum()
        if pos:
            result["fnr_" + g] = 100 * (1 - tp / pos)
        if neg:
            result["fpr_" + g] = 100 * counts[1:3, 3:].sum() / neg
        if tp:
            result["wrong_given_hit_" + g] = 100 * (1 - np.trace(counts[3:, 3:]) / tp)
    return result


def validate():
    rng = np.random.default_rng(452)
    for _ in range(60):
        a = rng.integers(0, 200, size=(3, 8, 8))
        if rng.random() < 0.5:
            a[:, 4] = 0
        m = a.sum(0)
        true = 100 * np.mean(
            [
                m[i, i] / (m[i].sum() + m[:, i].sum() - m[i, i])
                for i in range(3, 8)
                if m[i].sum()
            ]
        )
        v = disagreement(a)
        assert abs(true + v["error_wrong"] + v["error_presence"] - 100) < 1.0e-9
    a = np.zeros((3, 8, 8))
    a[0, 4, 4] = 20
    assert disagreement(a)["error_wrong"] == disagreement(a)["error_presence"] == 0
    a[1, 4, 3] = 20
    assert disagreement(a)["error_wrong"] == 50
    a[2, 1, 4] = 40
    assert disagreement(a)["error_extra_beyond"] == 50
    print("Exact oil-type IoU error partitions verified.")


if __name__ == "__main__":
    validate()
