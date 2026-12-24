"""Scoring de résiliation : comparaison de 4 modèles et explications SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

TARGET = "resiliation_6m"
CATEGORICAL = ["region", "canal_prefere"]
NUMERIC = ["age", "anciennete_ans", "nb_contrats", "contrat_auto", "contrat_habitation", "prime_annuelle",
           "prime_par_contrat", "hausse_prime_pct", "nb_sinistres_12m", "nb_appels_12m", "nb_reclamations_12m",
           "demenagement_recent", "changement_vehicule_recent", "naissance_12m", "jours_depuis_dernier_appel",
           "a_verbatim", "tonalite_verbatim"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return NUMERIC + [c for c in df.columns if c.startswith("theme_")]


def make_models(seed: int = 0) -> dict[str, object]:
    return {
        "Régression logistique": LogisticRegression(max_iter=2000, C=0.5),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=20, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, eval_metric="logloss"),
        "LightGBM": LGBMClassifier(n_estimators=400, num_leaves=15, learning_rate=0.03, min_child_samples=40,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                   verbose=-1),
    }


def pipeline(model, numeric: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def lift_top_decile(y: np.ndarray, p: np.ndarray) -> float:
    """Taux de résiliation dans les 10 % de clients les mieux scorés / taux moyen."""
    k = max(1, len(p) // 10)
    top = np.argsort(-p)[:k]
    return float(y[top].mean() / y.mean())


def lift_interval(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, level: float = 0.95,
                  seed: int = 0) -> tuple[float, float]:
    """Intervalle de confiance du lift (bootstrap sur les clients) : dit si l'écart entre deux modèles compte."""
    y, p = np.asarray(y), np.asarray(p)
    if y.sum() == 0:
        raise ValueError("aucune résiliation dans y : lift non défini")
    rng = np.random.default_rng(seed)
    values = []
    while len(values) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if y[i].any():
            values.append(lift_top_decile(y[i], p[i]))
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def gain_curve(y: np.ndarray, p: np.ndarray, steps: int = 10) -> pd.DataFrame:
    """Courbe de gains : part des résiliations captées quand on contacte les x % de clients les mieux scorés.

    Sert à dimensionner une campagne de rétention selon la capacité des conseillers.
    """
    y, p = np.asarray(y), np.asarray(p)
    if y.sum() == 0:
        raise ValueError("aucune résiliation dans y : courbe de gains non définie")
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[order])
    rows = []
    for i in range(1, steps + 1):
        k = max(1, int(round(len(y) * i / steps)))
        rows.append({"part_contactee": i / steps, "clients": k,
                     "resiliations_captees": int(cum[k - 1]),
                     "taux_capture": float(cum[k - 1] / y.sum())})
    return pd.DataFrame(rows)


def capacity_for_capture(y: np.ndarray, p: np.ndarray, target: float = 0.5) -> int:
    """Nombre minimal de clients à contacter (par score décroissant) pour capter `target` des résiliations."""
    if not 0 < target <= 1:
        raise ValueError("target doit être dans ]0, 1]")
    y, p = np.asarray(y), np.asarray(p)
    cum = np.cumsum(y[np.argsort(-p, kind="stable")])
    return int(np.searchsorted(cum, target * y.sum() - 1e-9) + 1)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> pd.DataFrame:
    """Score moyen et taux de résiliation observé, par tranche de clients de même effectif.

    Un score bien calibré se lit comme une probabilité : utile pour chiffrer les primes à risque."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p", kind="stable")
    df["tranche"] = np.arange(len(df)) * bins // len(df) + 1
    g = df.groupby("tranche")
    out = pd.DataFrame({"clients": g.size(), "score_moyen": g.p.mean(), "taux_observe": g.y.mean()})
    out["ecart"] = out.score_moyen - out.taux_observe
    return out.reset_index()


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 5) -> float:
    """Écart absolu moyen entre score et taux observé, pondéré par l'effectif des tranches (0 = parfait)."""
    t = calibration_table(y, p, bins)
    return float((t.ecart.abs() * t.clients).sum() / t.clients.sum())


def compare(df: pd.DataFrame, seed: int = 0):
    numeric = feature_columns(df)
    X, y = df[numeric + CATEGORICAL], df[TARGET].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    rows, fitted = [], {}
    for name, model in make_models(seed).items():
        pipe = pipeline(model, numeric).fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        rows.append({"modèle": name, "AUC": roc_auc_score(y_te, p), "PR-AUC": average_precision_score(y_te, p),
                     "Brier": brier_score_loss(y_te, p), "Lift top 10 %": lift_top_decile(y_te, p)})
        fitted[name] = pipe
    results = pd.DataFrame(rows).sort_values("AUC", ascending=False).reset_index(drop=True)
    return results, fitted, (X_te, y_te)


def shap_importance(pipe: Pipeline, X: pd.DataFrame, max_rows: int = 1500) -> pd.Series:
    """Importance globale SHAP (moyenne des |valeurs SHAP|) d'un modèle à arbres."""
    import shap

    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    Xt = pre.transform(X.iloc[:max_rows])
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    values = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(values, list):
        values = values[1]
    if values.ndim == 3:
        values = values[:, :, 1]
    return pd.Series(np.abs(values).mean(axis=0), index=names).sort_values(ascending=False)


def campaign_profit(y: np.ndarray, p: np.ndarray, value_saved: float, contact_cost: float,
                    success_rate: float = 0.3) -> pd.DataFrame:
    """Gain net d'une campagne de rétention selon le nombre de clients contactés.

    On contacte les clients par risque décroissant. Chaque résiliant contacté est
    retenu avec la probabilité `success_rate` et rapporte `value_saved` ; chaque
    contact coûte `contact_cost`. Renvoie une ligne par taille de campagne,
    ce qui permet de choisir combien de clients appeler plutôt qu'un seuil arbitraire."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p), kind="stable")
    caught = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    profit = caught * success_rate * value_saved - k * contact_cost
    return pd.DataFrame({"contactes": k, "resiliants_touches": caught, "gain_net": profit})


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    """Statistique de Kolmogorov-Smirnov : plus grand écart entre la part cumulée des
    résiliants et celle des clients fidèles quand on parcourt les scores par ordre
    décroissant. 0 = le score ne sépare rien, 1 = séparation parfaite. Indicateur
    classique en scoring, plus parlant pour les métiers que l'AUC."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.min() == y.max():
        raise ValueError("il faut des résiliants et des clients fidèles")
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    cum_pos = np.cumsum(y) / y.sum()
    cum_neg = np.cumsum(1 - y) / (1 - y).sum()
    last = np.r_[p[1:] != p[:-1], True]  # ne mesurer l'écart qu'entre deux scores différents
    return float(np.max(np.abs(cum_pos - cum_neg)[last]))


def gini_coefficient(y: np.ndarray, p: np.ndarray) -> float:
    """Indice de Gini du score (ou « accuracy ratio »), l'indicateur usuel en assurance
    et en crédit : 2 x AUC - 1, calculé ici à partir des rangs (Mann-Whitney), les
    ex aequo recevant le rang moyen. 0 = score aléatoire, 1 = classement parfait,
    négatif = score inversé."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("il faut des résiliants et des clients fidèles")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(2 * auc - 1)


def brier_skill_score(y: np.ndarray, p: np.ndarray) -> float:
    """Score de Brier rapporté à celui d'une prévision naïve qui donne à tout le monde
    le taux moyen de résiliation : 1 - Brier(modèle) / Brier(taux moyen).
    1 = probabilités parfaites, 0 = pas mieux que le taux moyen, négatif = pire.
    Utile car le Brier brut dépend du taux de résiliation et se compare mal d'un
    portefeuille à l'autre."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    base = y.mean()
    ref = brier_score_loss(y, np.full_like(p, base))
    if ref == 0:
        raise ValueError("il faut des résiliants et des clients fidèles")
    return float(1 - brier_score_loss(y, p) / ref)


def precision_recall_at_k(y: np.ndarray, p: np.ndarray, k: int) -> dict:
    """Précision et rappel quand on contacte les `k` clients les plus risqués.

    Précision = part de vrais résiliants parmi les k appelés (efficacité des conseillers) ;
    rappel = part de toutes les résiliations couvertes par ces k appels. Les ex aequo
    à la frontière sont départagés par l'ordre d'origine, comme dans `gain_curve`."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if not 1 <= k <= len(y):
        raise ValueError("k doit être compris entre 1 et le nombre de clients")
    if y.sum() == 0:
        raise ValueError("il faut au moins un résiliant")
    hits = int(y[np.argsort(-p, kind="stable")][:k].sum())
    return {"k": k, "resiliants_touches": hits, "precision": hits / k, "rappel": hits / int(y.sum())}


def paired_auc_difference(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 1000,
                          level: float = 0.95, seed: int = 0) -> dict:
    """Écart d'AUC entre deux modèles évalués sur les mêmes clients, avec intervalle de
    confiance par bootstrap apparié (on tire les mêmes clients pour les deux modèles).

    Le tirage apparié tient compte du fait que les deux modèles se trompent souvent sur les
    mêmes clients : l'intervalle est plus étroit et plus juste que deux intervalles séparés.
    Si l'intervalle contient 0, le tableau de comparaison ne permet pas de départager les modèles."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    if not len(y) == len(p_a) == len(p_b):
        raise ValueError("y, p_a et p_b doivent avoir la même longueur")
    if y.min() == y.max():
        raise ValueError("il faut des résiliants et des clients fidèles")
    rng = np.random.default_rng(seed)
    diffs = []
    while len(diffs) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    low, high = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return {"ecart_auc": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)),
            "ic_bas": float(low), "ic_haut": float(high), "significatif": bool(low > 0 or high < 0)}


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> dict:
    """Pente et intercept de calibration (régression logistique de y sur logit(p)).

    Un score parfaitement calibré donne une pente de 1 et un intercept de 0. Une pente
    inférieure à 1 signale des scores trop extrêmes (surapprentissage), un intercept
    non nul un niveau moyen décalé (par exemple un taux de résiliation qui a changé).
    Renvoie aussi `recalibrer`, la fonction p -> p corrigé (recalibration logistique
    sans réentraîner le modèle), à estimer sur un échantillon de calibration distinct.
    """
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    if len(np.unique(y)) < 2:
        raise ValueError("y doit contenir les deux classes")
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    slope, intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])

    def recalibrer(q):
        q = np.clip(np.asarray(q, dtype=float), eps, 1 - eps)
        return 1 / (1 + np.exp(-(intercept + slope * np.log(q / (1 - q)))))

    return {"pente": slope, "intercept": intercept, "recalibrer": recalibrer}


def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, groups: int = 10) -> dict:
    """Test de Hosmer-Lemeshow : le score est-il calibré tranche par tranche ?

    Les clients sont rangés par score croissant puis coupés en `groups` tranches de même
    taille. Dans chaque tranche on compare les résiliations observées à la somme des
    probabilités annoncées (et de même pour les non-résiliations) ; la statistique suit
    approximativement un khi-deux à `groups - 2` degrés de liberté. Une p-valeur faible
    (< 0,05) indique un écart de calibration à corriger (par exemple avec
    `calibration_slope_intercept`). Renvoie la statistique, la p-valeur et la table par tranche.
    """
    from scipy.stats import chi2

    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) != len(p):
        raise ValueError("y et p doivent avoir la même longueur")
    if groups < 3 or groups > len(y):
        raise ValueError("il faut 3 <= groups <= nombre de clients")
    order = np.argsort(p, kind="stable")
    rows = []
    for part in np.array_split(order, groups):
        n, obs, exp = len(part), y[part].sum(), p[part].sum()
        rows.append({"clients": n, "observés": obs, "attendus": exp,
                     "score moyen": exp / n, "taux observé": obs / n})
    table = pd.DataFrame(rows)
    n, obs, exp = table["clients"], table["observés"], table["attendus"]
    eps = 1e-12
    stat = float((((obs - exp) ** 2) / np.maximum(exp, eps)
                  + ((obs - exp) ** 2) / np.maximum(n - exp, eps)).sum())
    return {"statistique": stat, "p_valeur": float(chi2.sf(stat, groups - 2)), "table": table}
