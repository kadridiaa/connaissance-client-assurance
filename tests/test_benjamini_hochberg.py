import pytest

from connaissance.features import build_table
from connaissance.generate import generate
from connaissance.stats import benjamini_hochberg, signal_tests


def test_known_values():
    # Exemple calculé à la main : m = 4, p triées 0.01, 0.02, 0.03, 0.5
    adj = benjamini_hochberg([0.03, 0.01, 0.5, 0.02])
    assert adj == pytest.approx([0.04, 0.04, 0.5, 0.04])


def test_never_below_raw_and_capped_at_one():
    raw = [0.001, 0.2, 0.04, 0.9, 0.04]
    adj = benjamini_hochberg(raw)
    assert all(a >= r for a, r in zip(adj, raw))
    assert max(adj) <= 1


def test_monotone_in_raw_order():
    raw = [0.05, 0.001, 0.3, 0.02, 0.6]
    adj = benjamini_hochberg(raw)
    pairs = sorted(zip(raw, adj))
    assert all(a1 <= a2 for (_, a1), (_, a2) in zip(pairs, pairs[1:]))


def test_rejects_invalid():
    with pytest.raises(ValueError):
        benjamini_hochberg([0.2, 1.5])


def test_signal_tests_has_adjusted_column():
    out = signal_tests(build_table(generate(2500, seed=1)))
    col = out["p-value ajustée (BH)"]
    assert (col >= out["p-value"] - 1e-12).all()
