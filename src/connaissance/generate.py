"""Jeu de données synthétique mais réaliste d'un portefeuille d'assurance (IARD).

Trois tables, comme dans un entrepôt de données :
- clients    : une ligne par client (profil, contrats, prime, ancienneté, sinistres) ;
- evenements : journal d'événements datés (changement d'adresse, nouveau véhicule,
               réclamation, naissance, appel au service client) ;
- verbatims  : commentaires libres laissés après un contact ou une enquête.

La résiliation est tirée d'un modèle logistique dont on connaît les vrais facteurs :
cela permet de vérifier que les modèles et les tests statistiques retrouvent la réalité.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["Île-de-France", "Auvergne-Rhône-Alpes", "Provence-Alpes-Côte d'Azur", "Occitanie",
           "Nouvelle-Aquitaine", "Grand Est", "Bretagne", "Pays de la Loire"]
CANAUX = ["agence", "téléphone", "web", "application"]
REF_DATE = pd.Timestamp("2026-10-01")  # date d'observation ; la résiliation est mesurée sur les 6 mois suivants

# age moyen, ancienneté moyenne (ans), nb de contrats moyen, part auto, part habitation, sinistres/an
PROFILS = {
    "jeune_mono":      {"part": 0.25, "age": 27, "anc": 2,  "contrats": 1.1, "auto": 0.90, "hab": 0.35, "sin": 0.30},
    "famille_multi":   {"part": 0.30, "age": 43, "anc": 9,  "contrats": 3.0, "auto": 0.95, "hab": 0.95, "sin": 0.45},
    "senior_fidele":   {"part": 0.25, "age": 68, "anc": 22, "contrats": 1.8, "auto": 0.55, "hab": 0.95, "sin": 0.20},
    "sinistre_actif":  {"part": 0.20, "age": 45, "anc": 6,  "contrats": 1.6, "auto": 0.85, "hab": 0.60, "sin": 1.60},
}

VERBATIMS = {
    "prix": ["Ma cotisation a encore augmenté cette année, c'est trop cher",
             "J'ai trouvé moins cher ailleurs pour les mêmes garanties",
             "Le tarif ne correspond plus à mon budget",
             "Hausse de prime incompréhensible sans aucun sinistre"],
    "sinistre": ["Le remboursement de mon sinistre a pris plus de deux mois",
                 "Expert injoignable, dossier de sinistre toujours en attente",
                 "Indemnisation bien plus faible que prévu après le dégât des eaux",
                 "Gestion du sinistre rapide et efficace, merci"],
    "service": ["Conseiller très à l'écoute et disponible",
                "Impossible de joindre mon agence par téléphone",
                "Mon conseiller m'a bien expliqué les garanties",
                "Personne ne m'a rappelé malgré plusieurs demandes"],
    "digital": ["L'application est pratique pour déclarer un sinistre",
                "Le site plante quand je veux télécharger mon attestation",
                "Espace client clair et facile à utiliser",
                "Impossible de modifier mon adresse en ligne"],
}
NEGATIVE = {"prix": [0, 1, 2, 3], "sinistre": [0, 1, 2], "service": [1, 3], "digital": [1, 3]}


def generate(n: int = 6000, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    # Profils types d'un portefeuille réel (vérité terrain de la segmentation).
    profil = rng.choice(list(PROFILS), n, p=[p["part"] for p in PROFILS.values()])
    P = {k: np.array([PROFILS[x][k] for x in profil]) for k in ["age", "anc", "contrats", "auto", "hab", "sin"]}
    age = np.clip(rng.normal(P["age"], 6), 19, 90).round().astype(int)
    anciennete = np.clip(rng.gamma(4, P["anc"] / 4), 0.2, 45).round(1)
    nb_contrats = np.clip(rng.poisson(P["contrats"] - 1) + 1, 1, 5)
    auto = rng.random(n) < P["auto"]
    habitation = rng.random(n) < P["hab"]
    prime = (rng.lognormal(6.4, 0.3, n) * nb_contrats).round(2)
    hausse = np.clip(rng.normal(3.5, 3.0, n), -5, 18).round(1)  # % de hausse au dernier renouvellement
    sinistres = rng.poisson(P["sin"])
    sinistre_mal_gere = (sinistres > 0) & (rng.random(n) < 0.35)
    clients = pd.DataFrame({
        "client_id": ids, "age": age, "region": rng.choice(REGIONS, n), "canal_prefere": rng.choice(CANAUX, n,
        p=[0.38, 0.27, 0.22, 0.13]), "anciennete_ans": anciennete, "nb_contrats": nb_contrats,
        "contrat_auto": auto, "contrat_habitation": habitation, "prime_annuelle": prime,
        "hausse_prime_pct": hausse, "nb_sinistres_12m": sinistres, "profil_reel": profil,
    })

    # Journal d'événements des 12 derniers mois.
    events = []
    def add(mask, kind, days_max=365):
        for cid in ids[mask]:
            events.append((cid, REF_DATE - pd.Timedelta(days=int(rng.integers(1, days_max))), kind))
    demenage = rng.random(n) < 0.09
    nouveau_vehicule = auto & (rng.random(n) < 0.11)
    naissance = (age < 42) & (rng.random(n) < 0.06)
    reclamation = (sinistre_mal_gere & (rng.random(n) < 0.7)) | (rng.random(n) < 0.04)
    add(demenage, "changement_adresse", 180)
    add(nouveau_vehicule, "nouvelle_immatriculation", 180)
    add(naissance, "naissance")
    add(reclamation, "reclamation")
    appels = rng.poisson(1.2, n) + 2 * reclamation
    for cid, k in zip(ids, appels):
        for _ in range(k):
            events.append((cid, REF_DATE - pd.Timedelta(days=int(rng.integers(1, 365))), "appel_service_client"))
    evenements = pd.DataFrame(events, columns=["client_id", "date", "type"]).sort_values(["client_id", "date"])

    # Verbatims : un client sur deux en a laissé un ; le thème dépend de son vécu.
    verbs = []
    for i, cid in enumerate(ids):
        if rng.random() > 0.5:
            continue
        if hausse[i] > 7 and rng.random() < 0.7:
            theme = "prix"
        elif sinistres[i] > 0 and rng.random() < 0.7:
            theme = "sinistre"
        else:
            theme = rng.choice(list(VERBATIMS))
        options = VERBATIMS[theme]
        if theme == "sinistre":
            j = rng.choice(NEGATIVE["sinistre"]) if sinistre_mal_gere[i] else 3
        elif theme == "prix":
            j = rng.integers(0, 4)
        else:
            j = rng.integers(0, 4)
        verbs.append((cid, REF_DATE - pd.Timedelta(days=int(rng.integers(1, 300))), theme, options[j]))
    verbatims = pd.DataFrame(verbs, columns=["client_id", "date", "theme_reel", "texte"])

    # Vérité terrain : probabilité de résiliation dans les 6 mois.
    neg_prix = clients.client_id.isin(verbatims[verbatims.theme_reel == "prix"].client_id)
    # Effets non linéaires réalistes : la 1re année est fragile, et une forte hausse sans sinistre
    # (« hausse incompréhensible ») pèse bien plus qu'une hausse justifiée.
    hausse_injustifiee = (hausse > 6) & (sinistres == 0)
    logit = (-3.3 + 0.10 * hausse + 1.2 * hausse_injustifiee + 0.9 * (anciennete < 1) + 1.1 * demenage + 0.8 * nouveau_vehicule + 1.3 * reclamation
             + 0.9 * sinistre_mal_gere + 0.6 * neg_prix - 0.07 * anciennete - 0.45 * (nb_contrats - 1)
             - 0.012 * (age - 45) + 0.35 * (clients.canal_prefere == "web"))
    clients["resiliation_6m"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return {"clients": clients, "evenements": evenements, "verbatims": verbatims}


def save(tables: dict[str, pd.DataFrame], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.drop(columns=[c for c in df.columns if c in ("theme_reel", "profil_reel")]).to_csv(
            out / f"{name}.csv", index=False)
