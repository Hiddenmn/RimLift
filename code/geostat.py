"""Two-point fluid/solid counts, with both endpoints inside the specimen.

Store unordered phase-pair counts to keep both rotations and flips invariant.
The full array of counts is also sufficient to compute the fluid two-point
probability, the end-point fraction and an autocorrelation at each lag.
"""

import numpy as np
from numba import njit

LAGS = (1, 2, 4, 8, 16, 32, 64)


@njit
def counts_1d(a, step):
    h, w = a.shape
    rr = 0
    rf = 0
    ff = 0
    for i in range(h):
        for j in range(w - step):
            p = a[i, j]
            q = a[i, j + step]
            rr += p == 1 and q == 1
            rf += (p == 1 and q > 1) or (p > 1 and q == 1)
            ff += p > 1 and q > 1
    return rr, rf, ff


def counts(y):
    rows = []
    a = np.ascontiguousarray(y)
    b = np.ascontiguousarray(y.T)
    for step in LAGS:
        rows.append(np.add(counts_1d(a, step), counts_1d(b, step)))
    return np.array(rows, dtype="i8")


def describe(c):
    rr, rf, ff = np.moveaxis(np.asarray(c, dtype="f8"), -1, 0)
    total = rr + rf + ff
    if np.any(total <= 0):
        raise ValueError("No pair in the specimen")
    phi = (ff + 0.5 * rf) / total
    p2 = ff / total
    den = phi * (1 - phi)
    rho = np.divide(p2 - phi**2, den, out=np.full_like(den, np.nan), where=den > 0)
    return phi, p2, rho


def compare(a, b):
    va, sa, ra = describe(a)
    vb, sb, rb = describe(b)
    gap = np.abs(ra - rb)
    return dict(
        rho_mae=gap.mean(),
        rho_lag1=ra[0],
        frac_lag1=va[0],
        s2_mae=np.abs(sa - sb).mean(),
        **{f"lag_{d}": z for d, z in zip(LAGS, ra)},
    )


def validate():
    rng = np.random.default_rng(93317)
    for _ in range(7):
        y = rng.integers(0, 8, size=(149, 117), dtype="u1")
        c = counts(y)
        np.testing.assert_equal(c, counts(y.T))
        np.testing.assert_equal(c, counts(y[::-1, ::-1]))
        for z, step in enumerate(LAGS):
            ab = np.concatenate(
                [np.stack((a[:, :-step].ravel(), a[:, step:].ravel())) for a in (y, y.T)], axis=1
            )
            ab = ab[:, ab.min(0) > 0]
            u = np.concatenate([ab, ab[::-1]], axis=1) > 1
            np.testing.assert_allclose(describe(c)[2][z], np.corrcoef(u)[0, 1], atol=1e-13)
            np.testing.assert_equal(c[z].sum(), ab.shape[1])
        assert compare(c, c)["rho_mae"] == 0
    print("Symmetric two-point counts verified.")


if __name__ == "__main__":
    validate()
