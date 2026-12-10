"""Regression + bootstrap tests for shared/metrics.py (numbers checked by hand)."""
import numpy as np
import pytest

from shared.metrics import accuracy, bootstrap_ci, intervals_overlap, macro_f1, paired_delta_ci


def test_macro_f1_regression_hand_computed():
    # class0: tp=2 fp=1 fn=0 -> F1=0.8 ; class1: tp=1 fp=0 fn=1 -> F1=2/3 ; class2: tp=1 fp=0 fn=1 -> 2/3... computed below
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 0, 1, 2, 1]
    # c0: P=2/3 R=1 -> F1=0.8 ; c1: P=1/2 R=1/2 -> 0.5 ; c2: P=1 R=1/2 -> 2/3
    assert macro_f1(y_true, y_pred, 3) == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert accuracy(y_true, y_pred) == pytest.approx(4 / 6)


def test_perfect_and_worst():
    y = [0, 1, 2, 3] * 5
    assert macro_f1(y, y, 4) == 1.0
    assert macro_f1(y, [(v + 1) % 4 for v in y], 4) == 0.0


def test_bootstrap_ci_brackets_point_and_is_seeded():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    pred = np.where(rng.random(400) < 0.85, y, rng.integers(0, 4, 400))
    p, lo, hi = bootstrap_ci(y, pred, macro_f1, 4, n_boot=500, seed=3)
    assert lo <= p <= hi and hi - lo > 0
    assert (p, lo, hi) == bootstrap_ci(y, pred, macro_f1, 4, n_boot=500, seed=3)  # reproducible


def test_ci_narrows_with_more_data():
    rng = np.random.default_rng(1)
    def width(n):
        y = rng.integers(0, 4, n)
        pred = np.where(rng.random(n) < 0.8, y, rng.integers(0, 4, n))
        _, lo, hi = bootstrap_ci(y, pred, macro_f1, 4, n_boot=400, seed=0)
        return hi - lo
    assert width(2000) < width(100)


def test_paired_delta_ci_detects_a_real_improvement():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 4, 600)
    good = np.where(rng.random(600) < 0.92, y, rng.integers(0, 4, 600))
    weak = np.where(rng.random(600) < 0.55, y, rng.integers(0, 4, 600))
    d, lo, hi = paired_delta_ci(y, good, weak, macro_f1, 4, n_boot=500, seed=0)
    assert d > 0.2 and lo > 0  # interval excludes zero


def test_paired_delta_ci_straddles_zero_for_identical_models():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 4, 300)
    pred = np.where(rng.random(300) < 0.8, y, rng.integers(0, 4, 300))
    d, lo, hi = paired_delta_ci(y, pred, pred, macro_f1, 4, n_boot=200, seed=0)
    assert d == 0 and lo == 0 and hi == 0


def test_intervals_overlap():
    assert intervals_overlap(0.80, 0.90, 0.85, 0.95)
    assert not intervals_overlap(0.50, 0.60, 0.70, 0.80)
