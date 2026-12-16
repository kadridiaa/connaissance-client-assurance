import numpy as np
import pytest

from connaissance.stats import population_stability_index


def test_meme_distribution_psi_proche_de_zero():
    rng = np.random.default_rng(0)
    assert population_stability_index(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_decalage_donne_un_psi_eleve():
    rng = np.random.default_rng(1)
    assert population_stability_index(rng.normal(size=5000), rng.normal(1.0, 1, size=5000)) > 0.25


def test_valeurs_manquantes_ignorees_et_echantillon_vide_refuse():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    assert population_stability_index(x, x, bins=2) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        population_stability_index([np.nan], [1.0])
