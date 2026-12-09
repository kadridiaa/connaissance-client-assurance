"""Tests statistiques : les moments de vie et la hausse de prime sont-ils liés à la résiliation ?"""

from __future__ import annotations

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


def price_test(df: pd.DataFrame) -> dict:
    """Mann-Whitney : la hausse de prime des résiliés est-elle plus forte ?"""
    a = df.loc[df[TARGET] == 1, "hausse_prime_pct"]
    b = df.loc[df[TARGET] == 0, "hausse_prime_pct"]
    u, p = stats.mannwhitneyu(a, b, alternative="greater")
    rho, p_rho = stats.spearmanr(df["hausse_prime_pct"], df[TARGET])
    return {"médiane résiliés": a.median(), "médiane non résiliés": b.median(), "U": u, "p-value": p,
            "spearman": rho, "p-value spearman": p_rho}
