import math

import numpy as np
import pytest

from veracache.calibration import (
    CalibrationTable,
    build_table,
    calibrate,
    clopper_pearson_upper,
    stream_samples,
    sweep,
    wilson_upper,
)


def test_clopper_pearson_zero_errors_closed_form():
    # with k=0 the exact one-sided bound is 1 - alpha^(1/n)
    assert clopper_pearson_upper(0, 100, 0.95) == pytest.approx(1 - 0.05 ** (1 / 100), rel=1e-9)


def test_clopper_pearson_edges():
    assert clopper_pearson_upper(5, 5) == 1.0
    assert clopper_pearson_upper(0, 0) == 1.0
    assert 0.05 < clopper_pearson_upper(5, 100) < 0.12


def test_wilson_reasonable_and_monotone():
    a, b = wilson_upper(1, 100), wilson_upper(5, 100)
    assert 0.01 < a < b < 0.12
    assert wilson_upper(10, 1000) < wilson_upper(10, 100)
    # Wilson upper bound must always exceed the point estimate
    for k, n in [(0, 10), (3, 30), (50, 100)]:
        assert wilson_upper(k, n) >= k / n


def test_bounds_cover_truth_in_simulation():
    rng = np.random.default_rng(0)
    p, n, cover = 0.03, 400, 0
    for _ in range(400):
        k = rng.binomial(n, p)
        cover += clopper_pearson_upper(k, n, 0.95) >= p
    assert cover / 400 >= 0.93  # nominal 95 % coverage (exact test is conservative)


def _synthetic(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    same = rng.random(n) < 0.4
    sims = np.where(same, rng.normal(0.9, 0.05, n), rng.normal(0.6, 0.12, n)).clip(-1, 1)
    return sims, same


@pytest.mark.parametrize("budget", [0.01, 0.02, 0.05])
def test_calibrate_respects_budget_per_request(budget):
    s, y = _synthetic()
    r = calibrate(s, y, budget)
    assert r.feasible and r.upper_bound_error <= budget
    hit = s >= r.threshold
    assert (hit & ~y).sum() / s.size <= budget


def test_looser_budget_gives_lower_threshold_and_more_hits():
    s, y = _synthetic()
    r1, r5 = calibrate(s, y, 0.01), calibrate(s, y, 0.05)
    assert r5.threshold <= r1.threshold
    assert r5.hit_rate >= r1.hit_rate


def test_conditional_target_is_stricter():
    s, y = _synthetic()
    a = calibrate(s, y, 0.02, target="per_request")
    b = calibrate(s, y, 0.02, target="conditional")
    assert b.threshold >= a.threshold


def test_infeasible_budget_fails_safe():
    s = np.full(500, 0.99)
    y = np.zeros(500, dtype=bool)  # every candidate is wrong
    r = calibrate(s, y, 0.01)
    assert not r.feasible and r.threshold == 1.0


def test_clopper_vs_wilson_methods_both_run():
    s, y = _synthetic()
    assert calibrate(s, y, 0.02, method="wilson").feasible


def test_input_validation():
    with pytest.raises(ValueError):
        calibrate([], [], 0.01)


def test_sweep_math():
    rows = sweep([0.95, 0.91, 0.85, 0.5], [True, False, True, False], [0.9])
    r = rows[0]
    assert r["n_hits"] == 2 and r["n_false_hits"] == 1
    assert r["hit_rate"] == 0.5 and r["false_hit_rate"] == 0.5 and r["wrong_per_request"] == 0.25
    assert r["recall"] == 0.5


def test_table_roundtrip_and_lookup(tmp_path):
    s, y = _synthetic()
    cats = np.where(np.arange(s.size) % 2 == 0, "a", "b")
    t = build_table(s, y, [0.01, 0.05], "m", categories=cats)
    p = tmp_path / "c.json"
    t.save(p)
    t2 = CalibrationTable.load(p)
    assert t2.threshold(0.05) == t.threshold(0.05)
    assert t2.threshold(0.05, "a") is not None
    # unknown budget falls back to the strictest calibrated budget not looser than requested
    assert t2.threshold(0.03) == t2.threshold(0.01)
    assert t2.threshold(0.001) is None


def test_stream_samples_skip_exact_repeats_and_label_correctly():
    e = np.eye(4, dtype=np.float32)
    e[1] = (e[0] + 0.1 * e[1]) / math.sqrt(1.01)  # request 1 is near request 0
    prompts = ["how to sort a list", "sorting a list how", "how to sort a list", "unrelated thing"]
    intents = ["sort", "sort", "sort", "other"]
    s, y = stream_samples(e, intents, prompts=prompts, use_guards=False)
    assert len(s) == 2  # request 0 has no history; request 2 is an exact repeat -> skipped
    assert y[0] and s[0] > 0.9
    assert not y[1]
