import numpy as np
import pytest

from connaissance.models import capacity_for_capture, gain_curve


def test_perfect_score_captures_everything_first():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    g = gain_curve(y, p, steps=5)
    assert g.loc[0, "taux_capture"] == 1.0  # les 20 % les mieux scorés contiennent les 2 résiliations
    assert capacity_for_capture(y, p, 1.0) == 2


def test_gain_curve_is_monotone_and_ends_at_one():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 1000)
    p = y * 0.3 + rng.random(1000)
    g = gain_curve(y, p)
    assert g.taux_capture.is_monotonic_increasing
    assert g.taux_capture.iloc[-1] == pytest.approx(1.0)
    # un score informatif fait mieux que le hasard sur les 30 % premiers
    assert g.loc[g.part_contactee == 0.3, "taux_capture"].item() > 0.3


def test_capacity_matches_curve():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.1, 500)
    p = rng.random(500)
    k = capacity_for_capture(y, p, 0.5)
    order = np.argsort(-p, kind="stable")
    assert y[order][:k].sum() >= 0.5 * y.sum() > y[order][:k - 1].sum()


def test_invalid_inputs():
    with pytest.raises(ValueError):
        gain_curve(np.zeros(5), np.ones(5))
    with pytest.raises(ValueError):
        capacity_for_capture(np.ones(5), np.ones(5), 0)
