"""Paired algorithm comparisons on fixed collections, not inference over rocks."""

from __future__ import annotations
import numpy as np
from scipy.stats import t as student, binomtest


def holm(p):
    """Familywise adjustment, preserving the input order."""
    x = np.asarray(p, float)
    if x.ndim != 1 or np.any(~np.isfinite(x)) or not np.all((0 <= x) & (x <= 1)):
        raise ValueError("expected a finite vector of probabilities")
    order = np.argsort(x)
    q = np.empty_like(x)
    q[order] = np.minimum(1, np.maximum.accumulate(x[order] * np.arange(len(x), 0, -1)))
    return q


def ttest(delta, alpha=0.05):
    n = delta.size
    effect = delta.mean()
    se = delta.std(ddof=1) / np.sqrt(n)
    if se > 0:
        t = effect / se
        p = student.sf(abs(t), n - 1) * 2
    else:
        t = None
        p = float(effect == 0.0)
    error = student.ppf(1 - alpha / 2, n - 1) * se
    return dict(
        mean=effect, sd=delta.std(ddof=1), t=t, df=n - 1, lo=effect - error, hi=effect + error, p=p
    )


def paired(a, b, bootstrap=50000, seed=271828):
    """a,b are matched episode by specimen arrays; outside weights are equal."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 2 or a.shape != b.shape or len(a) < 2:
        raise ValueError("expected matched 2D arrays")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("unmatched or non-finite score")
    d = (a - b).mean(axis=1)
    n = len(d)
    pos = int(np.sum(d > 0))
    neg = int(np.sum(d < 0))
    signp = binomtest(pos, pos + neg, p=0.5, alternative="two-sided").pvalue if pos + neg else 1.0
    idx = np.random.default_rng(seed).integers(n, size=(bootstrap, n))
    q = np.quantile(d[idx].mean(1), [0.025, 0.975])
    t = ttest(d)
    return dict(
        **t,
        median=np.median(d),
        bootlo=q[0],
        boothi=q[1],
        win=pos,
        tie=n - pos - neg,
        loss=neg,
        n=n,
        sign_p=signp,
        core=(a - b).mean(0).tolist(),
        delta=d.tolist(),
    )


def family(methods, proposed, comparators, **options):
    if proposed in comparators or len(set(comparators)) != len(comparators):
        raise ValueError("comparison listed twice")
    stats = {c: paired(methods[proposed], methods[c], **options) for c in comparators}
    for short in ("p", "sign_p"):
        adjusted = holm([s[short] for s in stats.values()])
        for value, item in zip(adjusted, stats.values()):
            item[short + "_holm"] = value
    return stats


def paired_design_power(delta_sd, n, m, alpha=0.05):
    """Sensitivity under a Normal shift in paired differences, worst-case Bonferroni cutoff."""
    from scipy.stats import nct

    threshold = student.ppf(1 - alpha / (2 * m), n - 1)
    noncentrality = delta_sd * np.sqrt(n)
    power = float(
        nct.sf(threshold, n - 1, noncentrality) + nct.cdf(-threshold, n - 1, noncentrality)
    )
    if np.isfinite(power) and 0 <= power <= 1:
        return power
    # Some SciPy releases lose the smaller tail at large noncentrality.
    # Condition instead on the chi-squared denominator of the t statistic.
    from scipy.integrate import quad
    from scipy.special import ndtr
    from scipy.stats import chi2

    def conditional(u):
        cut = threshold * np.sqrt(chi2.ppf(u, n - 1) / (n - 1))
        return ndtr(noncentrality - cut) + ndtr(-noncentrality - cut)

    return float(quad(conditional, 0, 1, epsabs=1e-11)[0])


def validate():
    from scipy.stats import ttest_rel

    p = holm([0.5, 0.03, 0.01, 0.02])
    assert np.allclose(p, [0.5, 0.06, 0.04, 0.06])
    m = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]])
    a = m + 0.2
    z = paired(a, m * 0.95, 10000)
    v = ttest_rel(a.mean(1), 0.95 * m.mean(1))
    assert abs(z["p"] - v.pvalue) < 1e-12
    assert abs(z["t"] - v.statistic) < 1e-12
    assert z["win"] == 4 and z["sign_p"] == 0.125
    assert paired(m, m, 500)["p"] == 1.0
    assert paired_design_power(2.0, 60, 5) > 0.99999
    assert abs(paired_design_power(0.0, 60, 5) - 0.01) < 1e-9
    assert abs(paired_design_power(0.454024238, 60, 5) - 0.8) < 1e-6
    print("paired checks: pass")
    for n in (16, 20, 24, 28, 32, 36, 40):
        print(
            "n",
            n,
            "five contrasts",
            np.round([paired_design_power(s, n, 5) for s in [0.5, 0.7, 0.9, 1.1]], 3),
        )


if __name__ == "__main__":
    validate()
