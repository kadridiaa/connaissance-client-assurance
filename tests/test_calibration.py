import numpy as np
import pytest

from connaissance.models import calibration_table, expected_calibration_error


def test_calibrated_score_has_small_error_and_shifted_score_does_not():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.5, 20_000)
    y = rng.binomial(1, p)
    assert expected_calibration_error(y, p) < 0.01
    assert expected_calibration_error(y, p + 0.2) == pytest.approx(0.2, abs=0.01)


def test_bins_cover_all_customers_in_increasing_score():
    rng = np.random.default_rng(1)
    t = calibration_table(rng.binomial(1, 0.1, 103), rng.random(103), bins=5)
    assert t.clients.sum() == 103 and t.clients.max() - t.clients.min() <= 1
    assert t.score_moyen.is_monotonic_increasing
