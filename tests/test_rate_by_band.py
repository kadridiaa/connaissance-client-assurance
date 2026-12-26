import math

import pandas as pd
import pytest

from connaissance.generate import generate
from connaissance.stats import rate_by_band, wilson_interval


def test_wilson_matches_reference_values():
    # Valeurs de référence : 5 sur 10 à 95 % -> [0.2366, 0.7634]
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)


def test_wilson_stays_in_unit_interval_with_zero_events():
    low, high = wilson_interval(0, 20)
    assert low == 0.0 and 0 < high < 0.2
    low, high = wilson_interval(20, 20)
    assert 0.8 < low < 1 and high == 1.0


def test_wilson_rejects_bad_counts():
    with pytest.raises(ValueError):
        wilson_interval(3, 0)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_bands_count_every_client_once_and_keep_empty_bands():
    df = pd.DataFrame({"anciennete_ans": [0.5, 1, 2, 2.5, 10], "resiliation_6m": [1, 0, 1, 0, 0]})
    t = rate_by_band(df, "anciennete_ans", [0, 1, 3, 5, 10])
    assert t.clients.tolist() == [1, 3, 0, 1]   # 10 tombe dans la dernière tranche (fermée)
    assert t.resiliations.tolist() == [1, 1, 0, 0]
    assert t.tranche.tolist() == ["[0, 1[", "[1, 3[", "[3, 5[", "[5, 10]"]
    assert math.isnan(t.taux[2]) and math.isnan(t.ic_bas[2])
    assert t.taux[1] == pytest.approx(1 / 3)


def test_rejects_non_increasing_edges():
    df = pd.DataFrame({"x": [1], "resiliation_6m": [0]})
    with pytest.raises(ValueError):
        rate_by_band(df, "x", [0, 2, 2])


def test_first_year_clients_churn_more_on_generated_data():
    clients = generate(n=6000, seed=0)["clients"]
    t = rate_by_band(clients, "anciennete_ans", [0, 1, 5, 50])
    assert t.clients.sum() == len(clients)
    assert t.taux[0] > t.taux[2]
    assert t.ic_bas[0] > t.ic_haut[2]   # écart net, pas du hasard
