"""Segmentation clients : CAH (Ward) et nuées dynamiques (k-means), puis profilage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# Variables de comportement qui distinguent les profils. La prime par contrat et le nombre d'appels,
# testés aussi, ajoutaient surtout du bruit (silhouette et accord avec les profils réels plus faibles).
SEG_FEATURES = ["age", "anciennete_ans", "nb_contrats", "nb_sinistres_12m"]
LOG_FEATURES = ["anciennete_ans", "nb_sinistres_12m"]  # distributions très asymétriques


def segment(df: pd.DataFrame, k_range=range(3, 8), sample: int = 2500, seed: int = 0) -> dict:
    d = df[SEG_FEATURES].astype(float)
    d[LOG_FEATURES] = np.log1p(d[LOG_FEATURES])
    X = StandardScaler().fit_transform(d)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)  # la CAH est en O(n²) : échantillon
    Z = linkage(X[idx], method="ward")
    sil = {k: silhouette_score(X[idx], fcluster(Z, k, criterion="maxclust")) for k in k_range}
    k = max(sil, key=sil.get)

    # Les centres de la CAH initialisent les nuées dynamiques sur toute la base (approche classique CAH + k-means).
    cah = fcluster(Z, k, criterion="maxclust")
    centers = np.vstack([X[idx][cah == c].mean(axis=0) for c in range(1, k + 1)])
    km = KMeans(n_clusters=k, init=centers, n_init=1, random_state=seed).fit(X)
    km_free = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    truth = ({"ari_vs_profils_reels": adjusted_rand_score(df["profil_reel"], km.labels_)}
             if "profil_reel" in df else {})  # disponible seulement sur les données générées
    return {
        **truth, "k": k, "silhouettes": sil, "labels": km.labels_,
        "ari_cah_vs_kmeans": adjusted_rand_score(cah, km.labels_[idx]),
        "ari_init_cah_vs_libre": adjusted_rand_score(km.labels_, km_free.labels_),
    }


def profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    d = df.assign(segment=labels)
    prof = d.groupby("segment").agg(
        clients=("client_id", "size"), age=("age", "mean"), anciennete=("anciennete_ans", "mean"),
        nb_contrats=("nb_contrats", "mean"), prime_par_contrat=("prime_par_contrat", "mean"),
        sinistres=("nb_sinistres_12m", "mean"), appels=("nb_appels_12m", "mean"),
        taux_resiliation=("resiliation_6m", "mean"))
    prof["nom"] = [name_segment(r) for _, r in prof.iterrows()]
    return prof.round(2)


def name_segment(r: pd.Series) -> str:
    """Nom lisible d'un segment, à partir de ses traits dominants."""
    if r.nb_contrats >= 2.5:
        return "Multi-équipés fidèles"
    if r.sinistres >= 0.8 or r.appels >= 3:
        return "Sinistrés / fort contact"
    if r.age < 35:
        return "Jeunes mono-équipés"
    if r.anciennete >= 12:
        return "Seniors fidèles"
    return "Cœur de portefeuille"
