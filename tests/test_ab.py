import numpy as np
import pytest
from scipy import stats as st

from connaissance.stats import ab_sample_size


def test_planned_size_reaches_the_expected_power():
    """Simulation : avec l'effectif calculé, le test détecte l'effet dans environ 80 % des cas."""
    n = ab_sample_size(0.25, 0.2)
    rng = np.random.default_rng(0)
    a, b = rng.binomial(n, 0.25, 4000), rng.binomial(n, 0.20, 4000)
    p = (a + b) / (2 * n)
    z = (a - b) / n / np.sqrt(2 * p * (1 - p) / n)
    assert (np.abs(z) > st.norm.ppf(0.975)).mean() == pytest.approx(0.8, abs=0.03)


def test_smaller_effect_or_rarer_event_needs_more_customers():
    assert ab_sample_size(0.25, 0.1) > ab_sample_size(0.25, 0.2)
    assert ab_sample_size(0.08, 0.2) > ab_sample_size(0.25, 0.2)


def test_invalid_rates_are_rejected():
    for args in [(0, 0.2), (0.2, 0), (1.2, 0.2)]:
        with pytest.raises(ValueError):
            ab_sample_size(*args)
