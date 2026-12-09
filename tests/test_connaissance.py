import warnings

import pytest

from connaissance import models, segmentation, stats
from connaissance.features import add_text_features, build_table
from connaissance.generate import REF_DATE, generate
from connaissance.pipeline import recommend

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def table():
    t, _ = add_text_features(build_table(generate(2500, seed=1)))
    return t


def test_one_row_per_client_and_no_future_leak():
    tables = generate(800, seed=2)
    ev = tables["evenements"]
    ev.loc[len(ev)] = [1, REF_DATE + __import__("pandas").Timedelta(days=10), "changement_adresse"]
    t = build_table(tables)
    assert len(t) == 800 and t.client_id.is_unique
    # Un événement postérieur à la date d'observation ne doit pas compter.
    truth = tables["evenements"].query("client_id == 1 and type == 'changement_adresse' and date < @REF_DATE")
    assert t.loc[t.client_id == 1, "demenagement_recent"].item() == int(
        (truth.date >= REF_DATE - __import__("pandas").Timedelta(days=180)).any())


def test_models_beat_random_and_find_true_drivers(table):
    res, fitted, (X_te, _) = models.compare(table, seed=0)
    assert res["AUC"].min() > 0.7
    top = models.shap_importance(fitted["LightGBM"], X_te).head(6).index
    assert {"hausse_prime_pct", "anciennete_ans"} & set(top)


def test_life_event_signals_are_detected(table):
    s = stats.signal_tests(table).set_index("signal")
    assert s.loc["demenagement_recent", "risque relatif"] > 1.5
    assert s.loc["demenagement_recent", "p-value"] < 0.01


def test_segmentation_recovers_profiles(table):
    seg = segmentation.segment(table, seed=0)
    assert seg["k"] == 4
    assert seg["ari_vs_profils_reels"] > 0.4


def test_recommendation_follows_first_signal(table):
    row = table.iloc[0].copy()
    row["nb_reclamations_12m"], row["demenagement_recent"] = 1, 1
    assert recommend(row).startswith("Appel du conseiller")
    row["nb_reclamations_12m"] = 0
    assert "logement" in recommend(row)
