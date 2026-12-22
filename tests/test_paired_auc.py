import numpy as np
import pytest

from connaissance.models import paired_auc_difference


def _data(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.15, n)
    base = rng.normal(y * 1.0, 1.0)
    return rng, y, base


def test_clearly_better_model_is_significant():
    rng, y, base = _data()
    strong = base + y * 1.0
    r = paired_auc_difference(y, strong, base, n_boot=300)
    assert r["ecart_auc"] > 0
    assert r["significatif"]
    assert r["ic_bas"] > 0


def test_near_identical_models_are_not_separated():
    rng, y, base = _data(1)
    twin = base + rng.normal(0, 0.05, len(y))
    r = paired_auc_difference(y, twin, base, n_boot=300)
    assert r["ic_bas"] <= 0 <= r["ic_haut"]
    assert not r["significatif"]


def test_paired_interval_is_narrower_than_unpaired_spread():
    rng, y, base = _data(2)
    other = base + rng.normal(0, 0.3, len(y))
    r = paired_auc_difference(y, other, base, n_boot=300)
    assert r["ic_haut"] - r["ic_bas"] < 0.03


def test_bad_inputs():
    with pytest.raises(ValueError):
        paired_auc_difference(np.zeros(4), np.arange(4.0), np.arange(4.0))
    with pytest.raises(ValueError):
        paired_auc_difference(np.array([0, 1]), np.arange(3.0), np.arange(2.0))
