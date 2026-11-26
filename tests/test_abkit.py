import numpy as np
import pytest

from abkit.report import analyze, example_experiment
from abkit.simulate import cuped_check, peeking, power_check, ratio_check, srm_scenario
from abkit.stats import holm, obrien_fleming_bounds, sample_size_proportion, srm_check, two_proportion_z


def test_sample_size_matches_the_textbook_formula():
    # 4% baseline, +10% relative, alpha 0.05, power 0.8: about 39.5k per arm
    assert 39_000 < sample_size_proportion(0.04, 0.10) < 40_000


def test_planned_size_delivers_power_and_alpha():
    r = power_check(sims=800)
    assert 0.74 < r["power"] < 0.86 and r["false_positive_rate"] < 0.08


def test_obrien_fleming_matches_published_bounds():
    b = obrien_fleming_bounds(5)
    assert np.allclose(b, [4.877, 3.357, 2.680, 2.290, 2.031], atol=0.03)


def test_peeking_inflates_errors_and_sequential_bounds_fix_it():
    r = peeking(sims=1500)
    assert r["naive_peeking_reject_rate"] > 0.15
    assert r["obrien_fleming_reject_rate"] < 0.075


def test_cuped_adds_power_without_extra_false_positives():
    r = cuped_check(sims=200)
    assert r["power_cuped"] > r["power_plain"] + 0.08 and r["fpr_cuped"] < 0.09


def test_sessions_as_rows_inflates_false_positives():
    r = ratio_check(n=1500, sims=200)
    assert r["false_positive_rate_sessions_as_rows"] > 0.12 and r["false_positive_rate_delta_method"] < 0.1


def test_srm_flags_broken_logging():
    r = srm_scenario()
    assert r["srm_p"] < 1e-6 and r["relative_lift_seen_%"] > 3


def test_srm_check_passes_a_fair_split():
    assert srm_check(50_000, 50_100) > 0.5


def test_holm_is_step_down():
    assert holm([0.01, 0.04, 0.03, 0.2]) == [True, False, False, False]
    assert holm([0.001, 0.012, 0.03]) == [True, True, True]


def test_two_proportion_z_symmetry():
    d1, p1 = two_proportion_z(40, 1000, 55, 1000)
    d2, p2 = two_proportion_z(55, 1000, 40, 1000)
    assert d1 == pytest.approx(-d2) and p1 == pytest.approx(p2)


def test_report_runs_and_refuses_a_broken_split():
    df = example_experiment()
    assert analyze(df)["srm_ok"]
    broken = df.drop(df[(df.arm == "B")].index[:1500])
    assert not analyze(broken)["srm_ok"]
