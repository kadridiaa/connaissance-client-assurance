import numpy as np
import pytest

from connaissance.models import hosmer_lemeshow


def test_calibrated_scores_are_not_rejected():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.4, 5000)
    y = rng.random(5000) < p
    r = hosmer_lemeshow(y, p)
    assert r["p_valeur"] > 0.05
    assert len(r["table"]) == 10
    assert r["table"]["clients"].sum() == 5000


def test_overconfident_scores_are_rejected():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.4, 5000)
    y = rng.random(5000) < p
    r = hosmer_lemeshow(y, np.clip(p * 2, 0, 0.99))
    assert r["p_valeur"] < 0.001
    assert (r["table"]["attendus"] > r["table"]["observés"]).all()


def test_matches_hand_computation():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.4, 0.5, 0.7, 0.9])
    r = hosmer_lemeshow(y, p, groups=3)
    # tranches : (0.1, 0.2) obs 0 att 0.3 ; (0.4, 0.5) obs 1 att 0.9 ; (0.7, 0.9) obs 2 att 1.6
    expected = sum((o - e) ** 2 / e + (o - e) ** 2 / (2 - e) for o, e in [(0, 0.3), (1, 0.9), (2, 1.6)])
    assert r["statistique"] == pytest.approx(expected)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        hosmer_lemeshow([0, 1], [0.5], groups=3)
    with pytest.raises(ValueError):
        hosmer_lemeshow([0, 1, 1], [0.2, 0.5, 0.7], groups=2)
