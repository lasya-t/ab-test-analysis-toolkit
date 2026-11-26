"""One call for a finished experiment: guardrails first, then every metric, then a correction across metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from abkit.stats import cuped_test, holm, ratio_delta_test, srm_check, two_proportion_z, welch


def analyze(users: pd.DataFrame, arm_col: str = "arm", expected_share_a: float = 0.5) -> dict:
    """`users`: one row per randomised user with arm ('A'/'B'), converted (0/1), revenue, pre_revenue,
    sessions. Returns the SRM check and a table of metric results with Holm-adjusted decisions."""
    a, b = users[users[arm_col] == "A"], users[users[arm_col] == "B"]
    srm_p = srm_check(len(a), len(b), expected_share_a)
    rows = []
    d, p = two_proportion_z(int(a.converted.sum()), len(a), int(b.converted.sum()), len(b))
    rows.append(("conversion", a.converted.mean(), b.converted.mean(), d, p))
    d, p = welch(a.revenue.to_numpy(), b.revenue.to_numpy())
    rows.append(("revenue per user", a.revenue.mean(), b.revenue.mean(), d, p))
    d, p = cuped_test(a.revenue.to_numpy(), a.pre_revenue.to_numpy(), b.revenue.to_numpy(), b.pre_revenue.to_numpy())
    rows.append(("revenue per user (CUPED)", a.revenue.mean(), b.revenue.mean(), d, p))
    d, p = ratio_delta_test(a.revenue.to_numpy(), a.sessions.to_numpy(), b.revenue.to_numpy(), b.sessions.to_numpy())
    rows.append(("revenue per session (delta)", a.revenue.sum() / a.sessions.sum(),
                 b.revenue.sum() / b.sessions.sum(), d, p))
    table = pd.DataFrame(rows, columns=["metric", "A", "B", "diff", "p"])
    table["relative_%"] = 100 * table["diff"] / table["A"]
    # CUPED and plain revenue test the same hypothesis; correct across the distinct ones
    distinct = table.metric != "revenue per user"
    table["significant_after_holm"] = False
    table.loc[distinct, "significant_after_holm"] = holm(table.loc[distinct, "p"].tolist())
    return {"srm_p": srm_p, "srm_ok": srm_p > 0.001, "metrics": table.round(5),
            "verdict": "do not trust the metrics: the split is broken" if srm_p <= 0.001 else "split looks fine"}


def example_experiment(n: int = 20_000, conv_lift: float = 0.10, rev_lift: float = 0.04, seed: int = 7) -> pd.DataFrame:
    """A new upgrade checkout flow: more conversions, a little more revenue."""
    rng = np.random.default_rng(seed)
    arm = rng.choice(["A", "B"], n)
    is_b = arm == "B"
    z_pre = rng.standard_normal(n)
    pre = np.exp(2.5 + 0.8 * z_pre)
    revenue = np.exp(2.5 + 0.8 * (0.7 * z_pre + np.sqrt(0.51) * rng.standard_normal(n))) * np.where(is_b, 1 + rev_lift, 1)
    converted = rng.random(n) < 0.04 * np.where(is_b, 1 + conv_lift, 1)
    sessions = rng.poisson(4, n) + 1
    return pd.DataFrame({"user_id": np.arange(n), "arm": arm, "converted": converted.astype(int),
                         "revenue": revenue.round(2), "pre_revenue": pre.round(2), "sessions": sessions})
