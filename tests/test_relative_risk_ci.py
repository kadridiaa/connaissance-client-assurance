import math

import pytest

from connaissance.features import build_table
from connaissance.generate import generate
from connaissance.stats import relative_risk_ci, signal_tests


def test_matches_hand_computation():
    # 30 résiliations sur 100 clients exposés contre 50 sur 500 non exposés : RR = 3
    low, high = relative_risk_ci(30, 100, 50, 500)
    se = math.sqrt(1 / 30 - 1 / 100 + 1 / 50 - 1 / 500)
    assert low == pytest.approx(3 * math.exp(-1.959964 * se), rel=1e-5)
    assert high == pytest.approx(3 * math.exp(1.959964 * se), rel=1e-5)
    assert low < 3 < high


def test_interval_narrows_with_more_clients():
    small = relative_risk_ci(3, 10, 5, 50)
    big = relative_risk_ci(300, 1000, 500, 5000)
    assert big[1] - big[0] < small[1] - small[0]


def test_wider_interval_at_higher_confidence():
    l95, h95 = relative_risk_ci(30, 100, 50, 500)
    l99, h99 = relative_risk_ci(30, 100, 50, 500, alpha=0.01)
    assert l99 < l95 and h99 > h95


def test_rejects_empty_groups():
    with pytest.raises(ValueError):
        relative_risk_ci(0, 100, 50, 500)
    with pytest.raises(ValueError):
        relative_risk_ci(120, 100, 50, 500)


def test_signal_table_brackets_the_relative_risk():
    table = signal_tests(build_table(generate(2500, seed=1)))
    assert table.loc[table["signal"] == "demenagement_recent", "RR IC95 bas"].item() > 1
    assert (table["RR IC95 bas"] <= table["risque relatif"]).all()
    assert (table["risque relatif"] <= table["RR IC95 haut"]).all()
