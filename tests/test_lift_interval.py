import numpy as np
import pytest

from connaissance.models import lift_interval, lift_top_decile


def _data(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 0.4, n)
    return (rng.uniform(size=n) < p).astype(int), p


def test_interval_contains_the_observed_lift_and_is_reproducible():
    y, p = _data(2000)
    low, high = lift_interval(y, p, n_boot=300)
    assert low < lift_top_decile(y, p) < high
    assert (low, high) == lift_interval(y, p, n_boot=300)


def test_interval_narrows_with_more_customers():
    widths = []
    for n in (500, 8000):
        low, high = lift_interval(*_data(n), n_boot=300)
        widths.append(high - low)
    assert widths[1] < widths[0]


def test_no_churn_is_rejected():
    with pytest.raises(ValueError):
        lift_interval(np.zeros(50, dtype=int), np.arange(50))
