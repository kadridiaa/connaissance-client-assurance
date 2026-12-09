"""Construction de la table de modélisation (DuckDB) et analyse des verbatims (NLP)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from .generate import REF_DATE

SQL = (Path(__file__).parent / "features.sql").read_text(encoding="utf-8")

STOPWORDS = ("le la les de des du un une et en à a au aux pour par sur avec sans mon ma mes ce cette est "
             "pas plus que qui je j il elle on me m d l n ne se s y bien très encore toujours après").split()
NEGATIF = ("cher augmenté hausse moins ailleurs incompréhensible attente injoignable faible impossible "
           "plante rappelé budget mois").split()
POSITIF = "merci efficace rapide écoute disponible pratique clair facile expliqué".split()


def build_table(tables: dict[str, pd.DataFrame], ref_date: pd.Timestamp = REF_DATE) -> pd.DataFrame:
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    out = con.execute(SQL, {"ref_date": ref_date}).df()
    for c in ["contrat_auto", "contrat_habitation", "demenagement_recent", "changement_vehicule_recent",
              "naissance_12m"]:
        out[c] = out[c].astype(int)
    return out


def verbatim_topics(texts: pd.Series, n_topics: int = 4, seed: int = 0):
    """Thèmes des verbatims par NMF sur TF-IDF, et un score de tonalité par lexique.

    Renvoie (matrice client x thème, noms des thèmes, score de tonalité).
    """
    has_text = texts.str.len() > 0
    vec = TfidfVectorizer(stop_words=STOPWORDS, ngram_range=(1, 2), min_df=5)
    X = vec.fit_transform(texts[has_text])
    nmf = NMF(n_components=n_topics, random_state=seed, init="nndsvda", max_iter=500)
    W = nmf.fit_transform(X)
    vocab = np.array(vec.get_feature_names_out())
    names = [" / ".join(vocab[np.argsort(-comp)[:3]]) for comp in nmf.components_]
    full = np.zeros((len(texts), n_topics))
    full[has_text.to_numpy()] = W
    low = texts.str.lower()
    tone = (low.apply(lambda t: sum(w in t for w in POSITIF)) - low.apply(lambda t: sum(w in t for w in NEGATIF)))
    return full, names, tone.to_numpy()


def add_text_features(table: pd.DataFrame, n_topics: int = 4) -> tuple[pd.DataFrame, list[str]]:
    W, names, tone = verbatim_topics(table["verbatim"], n_topics)
    out = table.copy()
    for k in range(n_topics):
        out[f"theme_{k}"] = W[:, k]
    out["tonalite_verbatim"] = tone
    out["a_verbatim"] = (out["verbatim"].str.len() > 0).astype(int)
    return out, names
