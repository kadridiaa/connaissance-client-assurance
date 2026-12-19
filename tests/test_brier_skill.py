import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from connaissance.models import brier_skill_score


def test_reference_forecast_scores_zero():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 2_000)
    assert brier_skill_score(y, np.full(y.size, y.mean())) == pytest.approx(0.0)


def test_perfect_and_worse_than_base():
    y = np.array([0, 0, 0, 1])
    assert brier_skill_score(y, y.astype(float)) == pytest.approx(1.0)
    assert brier_skill_score(y, 1 - y.astype(float)) < 0


def test_matches_formula():
    rng = np.random.default_rng(5)
    y = rng.binomial(1, 0.1, 3_000)
    p = np.clip(0.1 + 0.3 * (y - 0.1) + rng.normal(0, 0.05, y.size), 0, 1)
    expected = 1 - brier_score_loss(y, p) / brier_score_loss(y, np.full(y.size, y.mean()))
    assert brier_skill_score(y, p) == pytest.approx(expected)
    assert 0 < brier_skill_score(y, p) < 1


def test_needs_both_classes():
    with pytest.raises(ValueError):
        brier_skill_score(np.ones(4), np.full(4, 0.5))
