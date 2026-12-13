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
        rows.append({"signal": s, "clients concernés": int(flag.sum()), "taux avec": with_,
                     "taux sans": without, "risque relatif": with_ / without, "chi2": chi2, "p-value": p})
    return pd.DataFrame(rows).sort_values("risque relatif", ascending=False)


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
