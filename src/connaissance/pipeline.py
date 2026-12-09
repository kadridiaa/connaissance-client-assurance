"""Enchaîne toute l'étude et renvoie ses résultats (utilisé par la CLI et le rapport)."""

from __future__ import annotations

import pandas as pd

from . import models, segmentation, stats
from .features import add_text_features, build_table
from .generate import generate


def recommend(row: pd.Series) -> str:
    """Action du plan de contact, selon le premier signal explicatif du client."""
    if row.nb_reclamations_12m > 0:
        return "Appel du conseiller : clore la réclamation en cours"
    if row.demenagement_recent:
        return "Proposer l'adaptation du contrat habitation au nouveau logement"
    if row.changement_vehicule_recent:
        return "Devis auto pour le nouveau véhicule avant la mise en concurrence"
    if row.hausse_prime_pct > 7:
        return "Revue tarifaire / geste commercial sur la hausse de prime"
    if row.nb_contrats == 1:
        return "Offre de multi-équipement"
    return "Contact de fidélisation standard"


def run(n: int = 6000, seed: int = 0) -> dict:
    tables = generate(n, seed)
    table, topic_names = add_text_features(build_table(tables))
    results, fitted, (X_te, y_te) = models.compare(table, seed)
    best = results.iloc[0]["modèle"]
    tree = best if best != "Régression logistique" else "LightGBM"
    importance = models.shap_importance(fitted[tree], X_te)

    seg = segmentation.segment(table, seed=seed)
    prof = segmentation.profile(table, seg["labels"])

    cols = models.feature_columns(table) + models.CATEGORICAL
    scored = table.assign(score=fitted[best].predict_proba(table[cols])[:, 1], segment=seg["labels"])
    scored["segment_nom"] = scored["segment"].map(prof["nom"])
    plan = (scored[scored.resiliation_6m == 0].nlargest(200, "score")  # clients encore en portefeuille
            .assign(action=lambda d: d.apply(recommend, axis=1)))
    return {
        "tables": tables, "table": table, "topics": topic_names, "results": results, "best": best,
        "fitted": fitted, "test": (X_te, y_te),
        "shap_model": tree, "importance": importance, "segmentation": seg, "profiles": prof,
        "signals": stats.signal_tests(table), "price": stats.price_test(table), "plan": plan,
    }
