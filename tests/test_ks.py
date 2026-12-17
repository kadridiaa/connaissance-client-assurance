import numpy as np
import pytest
from scipy.stats import ks_2samp

from connaissance.models import ks_statistic


def test_matches_two_sample_ks_test():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.2, 5_000)
    p = rng.normal(y * 0.8, 1.0)
    expected = ks_2samp(p[y == 1], p[y == 0]).statistic
    assert ks_statistic(y, p) == pytest.approx(expected)


def test_perfect_and_useless_scores():
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert ks_statistic(y, np.full(4, 0.5)) == pytest.approx(0.0)


def test_needs_both_classes():
    with pytest.raises(ValueError):
        ks_statistic(np.ones(3), np.array([0.1, 0.2, 0.3]))
