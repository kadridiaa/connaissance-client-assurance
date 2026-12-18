import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from connaissance.models import gini_coefficient


def test_equals_two_auc_minus_one_with_ties():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.15, 4_000)
    p = np.round(rng.normal(y * 0.7, 1.0), 1)  # arrondi : beaucoup d'ex aequo
    assert gini_coefficient(y, p) == pytest.approx(2 * roc_auc_score(y, p) - 1)


def test_bounds():
    y = np.array([0, 0, 1, 1])
    assert gini_coefficient(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert gini_coefficient(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(-1.0)
    assert gini_coefficient(y, np.full(4, 0.3)) == pytest.approx(0.0)


def test_needs_both_classes():
    with pytest.raises(ValueError):
        gini_coefficient(np.zeros(3), np.array([0.1, 0.2, 0.3]))
