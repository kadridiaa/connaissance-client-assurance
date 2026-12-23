import numpy as np
import pytest

from connaissance.models import population_stability_index


def test_same_distribution_is_stable():
    rng = np.random.default_rng(0)
    psi, detail = population_stability_index(rng.beta(2, 8, 5000), rng.beta(2, 8, 5000))
    assert psi < 0.02
    assert len(detail) == 10
    assert detail.part_attendue.sum() == pytest.approx(1)


def test_shifted_scores_drift():
    rng = np.random.default_rng(1)
    base = rng.beta(2, 8, 5000)
    psi_small, _ = population_stability_index(base, np.clip(base + 0.02, 0, 1))
    psi_big, _ = population_stability_index(base, rng.beta(4, 6, 5000))
    assert psi_small < psi_big
    assert psi_big > 0.25


def test_known_value_two_bins():
    exp = np.array([0.1, 0.2, 0.8, 0.9])
    act = np.array([0.1, 0.8, 0.85, 0.9])
    psi, d = population_stability_index(exp, act, bins=2)
    assert d.part_observee.tolist() == [0.25, 0.75]
    assert psi == pytest.approx((0.25 - 0.5) * np.log(0.5) + (0.75 - 0.5) * np.log(1.5))


def test_validation():
    with pytest.raises(ValueError):
        population_stability_index([0.1], [0.2], bins=1)
    with pytest.raises(ValueError):
        population_stability_index([], [0.2])
