import numpy as np
import pytest

from connaissance.models import calibration_slope_intercept, expected_calibration_error


def _sample(n, seed, true_logit):
    rng = np.random.default_rng(seed)
    z = rng.normal(-1.5, 1.2, n)
    y = rng.random(n) < 1 / (1 + np.exp(-true_logit(z)))
    return z, y.astype(int)


def test_calibrated_scores_have_slope_one_intercept_zero():
    z, y = _sample(20000, 0, lambda z: z)
    r = calibration_slope_intercept(y, 1 / (1 + np.exp(-z)))
    assert r["pente"] == pytest.approx(1, abs=0.06)
    assert r["intercept"] == pytest.approx(0, abs=0.06)


def test_overconfident_scores_have_slope_below_one_and_get_fixed():
    z, y = _sample(20000, 1, lambda z: z)
    p_over = 1 / (1 + np.exp(-2 * z))  # scores deux fois trop extrêmes
    r = calibration_slope_intercept(y, p_over)
    assert r["pente"] == pytest.approx(0.5, abs=0.05)
    z2, y2 = _sample(20000, 2, lambda z: z)
    p2 = 1 / (1 + np.exp(-2 * z2))
    fixed = r["recalibrer"](p2)
    assert expected_calibration_error(y2, fixed) < expected_calibration_error(y2, p2) / 2


def test_shifted_base_rate_shows_in_intercept():
    z, y = _sample(20000, 3, lambda z: z + 0.7)
    r = calibration_slope_intercept(y, 1 / (1 + np.exp(-z)))
    assert r["intercept"] == pytest.approx(0.7, abs=0.08)


def test_needs_both_classes():
    with pytest.raises(ValueError):
        calibration_slope_intercept(np.zeros(5), np.full(5, 0.2))
