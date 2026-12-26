"""Tests statistiques : les moments de vie et la hausse de prime sont-ils liés à la résiliation ?"""

from __future__ import annotations

import math

import pandas as pd
from scipy import stats

TARGET = "resiliation_6m"
SIGNALS = ["demenagement_recent", "changement_vehicule_recent", "naissance_12m", "nb_reclamations_12m"]


def signal_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SIGNALS:
        flag = df[s] > 0
        table = pd.crosstab(flag, df[TARGET])
        chi2, p, *_ = stats.chi2_contingency(table)
        with_, without = df.loc[flag, TARGET].mean(), df.loc[~flag, TARGET].mean()
        low, high = relative_risk_ci(int(df.loc[flag, TARGET].sum()), int(flag.sum()),
                                     int(df.loc[~flag, TARGET].sum()), int((~flag).sum()))
        rows.append({"signal": s, "clients concernés": int(flag.sum()), "taux avec": with_,
                     "taux sans": without, "risque relatif": with_ / without, "RR IC95 bas": low,
                     "RR IC95 haut": high, "chi2": chi2, "p-value": p})
    out = pd.DataFrame(rows)
    out["p-value ajustée (BH)"] = benjamini_hochberg(out["p-value"])
    return out.sort_values("risque relatif", ascending=False)


def benjamini_hochberg(pvalues) -> list[float]:
    """p-values ajustées par Benjamini-Hochberg (contrôle du taux de fausses découvertes).

    On teste plusieurs moments de vie à la fois : sans correction, un signal peut paraître
    significatif par hasard. Une p-value ajustée < 0.05 garde le taux de fausses découvertes
    sous 5 %. Renvoie les valeurs dans l'ordre d'entrée."""
    p = [float(x) for x in pvalues]
    if any(not 0 <= x <= 1 for x in p):
        raise ValueError("les p-values doivent être dans [0, 1]")
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        adjusted[i] = running
    return adjusted


def relative_risk_ci(events_a: int, n_a: int, events_b: int, n_b: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalle de confiance du risque relatif (groupe a / groupe b), méthode log de Katz.

    Sert à vérifier qu'un moment de vie multiplie vraiment le risque de résiliation
    (borne basse > 1) et pas seulement par hasard sur un petit groupe."""
    if not (0 < events_a <= n_a and 0 < events_b <= n_b):
        raise ValueError("il faut au moins un événement et pas plus d'événements que de clients dans chaque groupe")
    rr = (events_a / n_a) / (events_b / n_b)
    se = math.sqrt(1 / events_a - 1 / n_a + 1 / events_b - 1 / n_b)
    z = stats.norm.ppf(1 - alpha / 2)
    return rr * math.exp(-z * se), rr * math.exp(z * se)


def ab_sample_size(base_rate: float, relative_reduction: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Clients nécessaires par groupe (contactés / témoins) pour prouver une baisse relative des résiliations.

    Test bilatéral de comparaison de deux proportions, approximation normale."""
    if not 0 < base_rate < 1 or not 0 < relative_reduction < 1:
        raise ValueError("base_rate et relative_reduction doivent être dans ]0, 1[")
    p1, p2 = base_rate, base_rate * (1 - relative_reduction)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    mean = (p1 + p2) / 2
    num = z_a * math.sqrt(2 * mean * (1 - mean)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil((num / (p1 - p2)) ** 2)


def price_test(df: pd.DataFrame) -> dict:
    """Mann-Whitney : la hausse de prime des résiliés est-elle plus forte ?"""
    a = df.loc[df[TARGET] == 1, "hausse_prime_pct"]
    b = df.loc[df[TARGET] == 0, "hausse_prime_pct"]
    u, p = stats.mannwhitneyu(a, b, alternative="greater")
    rho, p_rho = stats.spearmanr(df["hausse_prime_pct"], df[TARGET])
    return {"médiane résiliés": a.median(), "médiane non résiliés": b.median(), "U": u, "p-value": p,
            "spearman": rho, "p-value spearman": p_rho}


def population_stability_index(expected, actual, bins: int = 10) -> float:
    """PSI entre deux distributions d'une variable (ex. score du mois d'apprentissage vs mois courant).

    Les classes sont les quantiles de `expected`. Repères usuels : < 0.1 stable,
    0.1–0.25 à surveiller, > 0.25 dérive importante (réentraîner le modèle).
    """
    import numpy as np

    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) == 0 or len(a) == 0:
        raise ValueError("les deux échantillons doivent contenir des valeurs")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    eps = 1e-4
    pe, pa = np.clip(pe, eps, None), np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def wilson_interval(events: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalle de Wilson d'une proportion (événements / n).

    Contrairement à l'intervalle « p ± z·√(p(1-p)/n) », il reste dans [0, 1] et ne se réduit
    pas à un point quand le groupe est petit ou qu'aucun client n'a résilié."""
    if n <= 0 or not 0 <= events <= n:
        raise ValueError("il faut n > 0 et 0 <= événements <= n")
    z = stats.norm.ppf(1 - alpha / 2)
    p = events / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - demi), min(1.0, centre + demi)


def rate_by_band(df: pd.DataFrame, column: str, edges, target: str = TARGET, alpha: float = 0.05) -> pd.DataFrame:
    """Taux de résiliation par tranche d'une variable (ex. ancienneté), avec intervalle de Wilson.

    `edges` donne les bornes des tranches [a, b[ ; la dernière tranche est fermée à droite.
    Les tranches vides sont gardées (effectif 0, taux et bornes vides) pour que le tableau
    ait toujours la même forme d'un mois sur l'autre."""
    edges = list(edges)
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("il faut au moins deux bornes strictement croissantes")
    rows = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        last = i == len(edges) - 2
        mask = (df[column] >= a) & ((df[column] <= b) if last else (df[column] < b))
        n = int(mask.sum())
        ev = int(df.loc[mask, target].sum())
        low, high = wilson_interval(ev, n, alpha) if n else (float("nan"), float("nan"))
        rows.append({"tranche": f"[{a:g}, {b:g}{']' if last else '['}", "clients": n, "resiliations": ev,
                     "taux": ev / n if n else float("nan"), "ic_bas": low, "ic_haut": high})
    return pd.DataFrame(rows)
