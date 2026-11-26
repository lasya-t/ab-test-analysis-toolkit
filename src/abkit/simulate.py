"""Simulations that check each method does what it claims: false-positive rate, power, variance reduction."""
from __future__ import annotations

import numpy as np
from scipy import stats

from abkit.stats import (cuped, cuped_test, holm, obrien_fleming_bounds, ratio_delta_test, sample_size_proportion,
                         srm_check, two_proportion_z, welch)


def power_check(p: float = 0.04, mde_rel: float = 0.10, sims: int = 2000, seed: int = 0) -> dict:
    """Run the planned sample size many times, with and without the effect."""
    rng = np.random.default_rng(seed)
    n = sample_size_proportion(p, mde_rel)
    hits = {"aa": 0, "ab": 0}
    for _ in range(sims):
        xa = rng.binomial(n, p)
        hits["aa"] += two_proportion_z(xa, n, rng.binomial(n, p), n)[1] < 0.05
        hits["ab"] += two_proportion_z(xa, n, rng.binomial(n, p * (1 + mde_rel)), n)[1] < 0.05
    return {"n_per_arm": n, "false_positive_rate": hits["aa"] / sims, "power": hits["ab"] / sims}


def peeking(p: float = 0.04, n_per_look: int = 4000, looks: int = 10, sims: int = 4000, lift: float = 0.0,
            seed: int = 1) -> dict:
    """Check the result after every batch of users and stop at the first 'significant' look."""
    rng = np.random.default_rng(seed)
    bounds = obrien_fleming_bounds(looks)
    naive = seq = final_only = 0
    stop_looks = []
    for _ in range(sims):
        xa = rng.binomial(n_per_look, p, looks).cumsum()
        xb = rng.binomial(n_per_look, p * (1 + lift), looks).cumsum()
        n = n_per_look * np.arange(1, looks + 1)
        pa, pb, pool = xa / n, xb / n, (xa + xb) / (2 * n)
        z = (pb - pa) / np.sqrt(pool * (1 - pool) * 2 / n)
        naive += np.any(np.abs(z) > 1.96)
        crossed = np.flatnonzero(np.abs(z) >= bounds)
        seq += len(crossed) > 0
        if len(crossed):
            stop_looks.append(crossed[0] + 1)
        final_only += abs(z[-1]) > 1.96
    return {"lift": lift, "looks": looks, "naive_peeking_reject_rate": round(naive / sims, 3),
            "obrien_fleming_reject_rate": round(seq / sims, 3), "single_final_test_reject_rate": round(final_only / sims, 3),
            "mean_stopping_look_when_rejected": round(float(np.mean(stop_looks)), 1) if stop_looks else None}


def revenue_users(n: int, rng, lift: float = 0.0, rho: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Revenue per user (heavy-tailed) and the same user's revenue in the month before the test."""
    z_pre = rng.standard_normal(n)
    z_now = rho * z_pre + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    pre = np.exp(2.5 + 0.8 * z_pre)
    now = np.exp(2.5 + 0.8 * z_now) * (1 + lift)
    return now, pre


def cuped_check(n: int = 5000, lift: float = 0.03, sims: int = 1000, seed: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    plain = cup = plain_aa = cup_aa = 0
    var_ratio = []
    for _ in range(sims):
        ya, xa = revenue_users(n, rng)
        yb, xb = revenue_users(n, rng, lift)
        yc, xc = revenue_users(n, rng)
        plain += welch(ya, yb)[1] < 0.05
        cup += cuped_test(ya, xa, yb, xb)[1] < 0.05
        plain_aa += welch(ya, yc)[1] < 0.05
        cup_aa += cuped_test(ya, xa, yc, xc)[1] < 0.05
        y, x = np.concatenate([ya, yb]), np.concatenate([xa, xb])
        var_ratio.append(np.var(cuped(y, x)) / np.var(y))
    return {"n_per_arm": n, "lift": lift, "power_plain": plain / sims, "power_cuped": cup / sims,
            "fpr_plain": plain_aa / sims, "fpr_cuped": cup_aa / sims,
            "variance_kept_%": round(100 * float(np.mean(var_ratio)), 1)}


def session_users(n: int, rng) -> tuple[np.ndarray, np.ndarray, list]:
    """Users with a varying number of sessions; each user has their own spending level."""
    sessions = rng.poisson(4, n) + 1
    level = rng.lognormal(0, 0.8, n)
    per_session = [rng.exponential(level[i], sessions[i]) for i in range(n)]
    revenue = np.array([s.sum() for s in per_session])
    return revenue, sessions.astype(float), per_session


def ratio_check(n: int = 3000, sims: int = 1000, seed: int = 3) -> dict:
    """A/A test on revenue per session: sessions-as-rows t-test vs the user-level delta method."""
    rng = np.random.default_rng(seed)
    naive = delta = 0
    for _ in range(sims):
        ra, sa, pa = session_users(n, rng)
        rb, sb, pb = session_users(n, rng)
        naive += welch(np.concatenate(pa), np.concatenate(pb))[1] < 0.05
        delta += ratio_delta_test(ra, sa, rb, sb)[1] < 0.05
    return {"false_positive_rate_sessions_as_rows": naive / sims, "false_positive_rate_delta_method": delta / sims}


def srm_scenario(n: int = 200_000, dropped_share: float = 0.05, seed: int = 4) -> dict:
    """No real effect, but the treatment's logging loses its least engaged users (bots, instant bounces).

    Conversion rises with engagement, so losing the bottom 5% of B makes B look better than it is.
    """
    rng = np.random.default_rng(seed)
    eng_a, eng_b = rng.random(n), rng.random(n)
    conv_a, conv_b = rng.random(n) < 0.08 * eng_a, rng.random(n) < 0.08 * eng_b  # 4% on average
    logged_b = conv_b[eng_b > dropped_share]
    diff, p = two_proportion_z(conv_a.sum(), n, logged_b.sum(), len(logged_b))
    return {"users_a": n, "users_b_logged": len(logged_b), "srm_p": srm_check(n, len(logged_b)),
            "relative_lift_seen_%": round(100 * diff / conv_a.mean(), 2), "p_value": round(p, 4)}


def many_metrics(metrics: int = 10, n: int = 5000, sims: int = 2000, seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    any_raw = any_holm = 0
    for _ in range(sims):
        ps = [stats.ttest_ind(rng.standard_normal(n), rng.standard_normal(n)).pvalue for _ in range(metrics)]
        any_raw += min(ps) < 0.05
        any_holm += any(holm(ps))
    return {"metrics": metrics, "chance_of_a_false_win_raw": any_raw / sims, "chance_with_holm": any_holm / sims}
