"""The analysis functions. Each one is checked by simulation in abkit.simulate."""
from __future__ import annotations

import numpy as np
from scipy import stats


def sample_size_proportion(p: float, mde_rel: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm to detect a relative lift `mde_rel` on a conversion rate `p` (two-sided)."""
    p2 = p * (1 + mde_rel)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p + p2) / 2
    n = (z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p * (1 - p) + p2 * (1 - p2))) ** 2 / (p2 - p) ** 2
    return int(np.ceil(n))


def srm_check(n_a: int, n_b: int, expected_share_a: float = 0.5) -> float:
    """Sample ratio mismatch: p-value that the split matches the design. Tiny p = broken assignment."""
    total = n_a + n_b
    return float(stats.chisquare([n_a, n_b], [total * expected_share_a, total * (1 - expected_share_a)]).pvalue)


def two_proportion_z(x_a: int, n_a: int, x_b: int, n_b: int) -> tuple[float, float]:
    """Returns (absolute difference B - A, two-sided p-value)."""
    pa, pb = x_a / n_a, x_b / n_b
    pool = (x_a + x_b) / (n_a + n_b)
    se = np.sqrt(pool * (1 - pool) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se
    return pb - pa, float(2 * stats.norm.sf(abs(z)))


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    return float(b.mean() - a.mean()), float(stats.ttest_ind(b, a, equal_var=False).pvalue)


def cuped(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Remove the part of the metric explained by a pre-experiment covariate (same theta for both arms)."""
    theta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean())


def cuped_test(y_a, x_a, y_b, x_b) -> tuple[float, float]:
    y = cuped(np.concatenate([y_a, y_b]), np.concatenate([x_a, x_b]))
    return welch(y[:len(y_a)], y[len(y_a):])


def ratio_delta_test(num_a, den_a, num_b, den_b) -> tuple[float, float]:
    """Compare sum(num)/sum(den) between arms when users are the randomisation unit (delta method).

    E.g. revenue per session: sessions of one user are correlated, so treating sessions as independent rows
    understates the variance.
    """
    def ratio_and_var(num, den):
        n = len(num)
        mx, my = den.mean(), num.mean()
        r = my / mx
        var = (np.var(num, ddof=1) - 2 * r * np.cov(num, den)[0, 1] + r ** 2 * np.var(den, ddof=1)) / (n * mx ** 2)
        return r, var
    ra, va = ratio_and_var(num_a, den_a)
    rb, vb = ratio_and_var(num_b, den_b)
    z = (rb - ra) / np.sqrt(va + vb)
    return float(rb - ra), float(2 * stats.norm.sf(abs(z)))


def obrien_fleming_bounds(looks: int, alpha: float = 0.05) -> np.ndarray:
    """|z| thresholds for `looks` equally spaced analyses (Lan-DeMets O'Brien-Fleming spending), found by
    simulating the joint distribution of the z-statistics so the overall false-positive rate is `alpha`."""
    rng = np.random.default_rng(12345)
    sims = rng.standard_normal((1_000_000, looks)).cumsum(axis=1) / np.sqrt(np.arange(1, looks + 1))
    t = np.arange(1, looks + 1) / looks
    # cumulative alpha by look: the one-sided Lan-DeMets O'Brien-Fleming function at alpha/2, on both sides
    spend = 4 * (1 - stats.norm.cdf(stats.norm.ppf(1 - alpha / 4) / np.sqrt(t)))
    bounds, alive = [], np.ones(len(sims), bool)
    spent = 0.0
    for k in range(looks):
        target = spend[k] - spent  # alpha allowed at this look
        z = np.abs(sims[alive, k])
        if k == 0:  # the first look has an exact answer; simulating a 1-in-100,000 tail would be noisy
            b = stats.norm.ppf(1 - target / 2)
        else:
            need = target * len(sims)
            b = np.inf if need < 1 else np.sort(z)[::-1][int(need) - 1]
        bounds.append(b)
        hit = np.zeros(len(sims), bool)
        hit[np.flatnonzero(alive)] = np.abs(sims[alive, k]) >= b
        spent += hit.sum() / len(sims)
        alive &= ~hit
    return np.array(bounds)


def holm(pvalues: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down: which hypotheses are rejected, controlling the family-wise error rate."""
    order = np.argsort(pvalues)
    reject = np.zeros(len(pvalues), bool)
    for rank, i in enumerate(order):
        if pvalues[i] <= alpha / (len(pvalues) - rank):
            reject[i] = True
        else:
            break
    return list(reject)
