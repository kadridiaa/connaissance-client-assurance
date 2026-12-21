import numpy as np
import pytest

from connaissance.models import capacity_for_capture, precision_recall_at_k


def test_small_example():
    y = np.array([1, 0, 1, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    r = precision_recall_at_k(y, p, 3)
    assert r["resiliants_touches"] == 2
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["rappel"] == pytest.approx(2 / 3)


def test_everyone_contacted_gives_full_recall():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 500)
    r = precision_recall_at_k(y, rng.random(500), 500)
    assert r["rappel"] == 1.0
    assert r["precision"] == pytest.approx(y.mean())


def test_consistent_with_capacity_for_capture():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.15, 2_000)
    p = rng.normal(y * 1.2, 1.0)
    k = capacity_for_capture(y, p, 0.5)
    assert precision_recall_at_k(y, p, k)["rappel"] >= 0.5
    assert precision_recall_at_k(y, p, k - 1)["rappel"] < 0.5


@pytest.mark.parametrize("k", [0, 7])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        precision_recall_at_k(np.array([0, 1, 0, 1, 0, 0]), np.arange(6.0), k)
