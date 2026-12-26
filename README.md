# Connaissance client en assurance : qui va résilier, et que faire ?

Une équipe marketing d'assureur veut savoir **quels clients risquent de résilier**, **pourquoi**, et **qui appeler en priorité, avec quel message**. Ce projet couvre toute la chaîne d'une étude de connaissance client, sur un portefeuille IARD de 6 000 clients :

1. **Base de données** : trois tables (clients, journal d'événements, verbatims) agrégées en SQL avec DuckDB, sans fuite du futur.
2. **Score de résiliation** : régression logistique, Random Forest, XGBoost et LightGBM comparés, avec explications SHAP.
3. **Moments de vie** (signaux faibles) : déménagement, nouveau véhicule, naissance et réclamation détectés dans le journal d'événements, puis testés statistiquement.
4. **Segmentation** : CAH (Ward) puis nuées dynamiques (k-means).
5. **Verbatims** : thèmes extraits automatiquement (TF-IDF + NMF) et tonalité.
6. **Plan de contact** : les 200 clients les plus à risque, chacun avec une action adaptée à son premier signal.

Le tout produit un **rapport HTML** pensé pour être présenté simplement.

![Rapport](docs/rapport.png)

## Données

Les données sont **synthétiques mais construites comme un vrai portefeuille** :
- 4 profils types : jeunes mono-équipés, familles multi-équipées, seniors fidèles, clients sinistrés ;
- des effets réalistes sur la résiliation : hausse de prime, première année de contrat fragile, hausse « injustifiée » sans sinistre, réclamations, sinistres mal gérés, moments de vie, multi-équipement protecteur.

Comme les vrais facteurs sont connus, on peut **vérifier** que les modèles, les tests et la segmentation retrouvent la réalité. C'est ce que font les tests. Les profils réels ne sont jamais donnés aux modèles.

## Stack et choix

| Outil | Pourquoi |
|---|---|
| DuckDB (SQL) | Construire la table de modélisation comme dans un entrepôt (CTE, `FILTER`, `BOOL_OR`, fenêtre de dates paramétrée), directement sur des DataFrames. |
| scikit-learn | Pipelines (normalisation + encodage + modèle), régression logistique, Random Forest, k-means, NMF, métriques. |
| XGBoost, LightGBM | Gradient boosting, la référence sur données tabulaires en assurance. |
| SHAP | Expliquer le score : quels facteurs pèsent, globalement et pour un client. |
| SciPy | CAH (Ward), χ², Mann-Whitney, Spearman. |
| Matplotlib | Graphiques intégrés au rapport HTML autonome. |

## Architecture

```
src/connaissance/
  generate.py      Portefeuille synthétique : clients, événements, verbatims, vérité terrain
  features.sql     Table de modélisation (DuckDB) : agrégats 12 mois, moments de vie 6 mois
  features.py      Exécution du SQL + thèmes et tonalité des verbatims
  models.py        4 modèles, AUC / PR-AUC / Brier / lift, importance SHAP
  stats.py         χ² et risque relatif avec IC 95 % (Katz) sur les moments de vie (p-values corrigées par Benjamini-Hochberg), Mann-Whitney et Spearman sur la hausse de prime
  segmentation.py  CAH -> choix de k (silhouette) -> k-means initialisé par la CAH, profilage
  pipeline.py      Enchaîne l'étude et construit le plan de contact
  report.py        Rapport HTML
tests/             5 tests (pas de fuite du futur, vrais facteurs retrouvés, segments retrouvés…)
```

## Lancer le projet

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -e ".[dev]"

python -m connaissance            # données dans data/, rapport dans report/rapport.html
pytest
```

## Résultats

| Modèle | AUC | PR-AUC | Lift top 10 % |
|---|---|---|---|
| Régression logistique | 0,817 | 0,316 | ×4,4 |
| Random Forest | 0,816 | 0,322 | ×4,4 |
| XGBoost | 0,796 | 0,314 | ×3,7 |
| LightGBM | 0,787 | 0,299 | ×3,6 |

- **Le lift de 4,4** signifie qu'en appelant les 10 % de clients au score le plus élevé, on trouve 4,4 fois plus de futurs résiliés qu'au hasard. L'intervalle à 95 % (`models.lift_interval`, bootstrap sur les 1 800 clients de test) va de 3,7 à 5,2 : les écarts entre modèles du tableau restent à prendre avec prudence. `models.paired_auc_difference` compare deux modèles sur les mêmes clients (bootstrap apparié) et dit si leur écart d'AUC est significatif.
- **Courbe de gains** (`models.gain_curve`) : sur le jeu de test, contacter 10 % des clients capte 44 % des résiliations, 20 % en capte 63 %, 30 % en capte 74 %. `models.capacity_for_capture(y, p, 0.5)` donne le nombre d'appels nécessaires pour capter la moitié des résiliations (247 clients sur 1 800), ce qui permet de dimensionner la campagne selon la capacité des conseillers. `models.precision_recall_at_k(y, p, k)` donne, pour k appels, la part de vrais résiliants parmi les clients appelés (précision) et la part des résiliations couvertes (rappel).
- **Calibration** (`models.calibration_table`) : l'écart moyen entre le score et le taux de résiliation observé est de 0,4 point pour la régression logistique, contre 2,6 points pour la Random Forest. Dans la tranche la plus risquée, elle annonce 24,8 % et on observe 24,4 % : le score se lit directement comme une probabilité. `models.calibration_slope_intercept` mesure la pente et l'intercept de calibration (1 et 0 si le score est juste) et renvoie une fonction de recalibration logistique, utile quand le taux de résiliation change sans qu'il faille réentraîner le modèle. `models.hosmer_lemeshow` fait le test de Hosmer-Lemeshow (khi-deux sur dix tranches de score) : une p-valeur sous 0,05 signale un écart de calibration à corriger.
- **Résiliation par ancienneté** (`stats.rate_by_band`, intervalle de Wilson) : 24,4 % des clients de moins d'un an résilient (IC 95 % : 19,1–30,7 %), contre 6,5 % entre 5 et 10 ans et 3,0 % au-delà de 10 ans. Les intervalles ne se recouvrent pas : la première année est la période où l'accompagnement compte le plus.
- **La régression logistique tient tête au boosting.** C'est un résultat à assumer. Avec peu de variables bien construites et des effets surtout additifs, un modèle simple, calibré et explicable suffit. Les arbres ne prennent l'avantage que là où il y a des interactions, comme la hausse forte *sans* sinistre. Dans une version de départ où tous les effets étaient linéaires, la logistique dominait nettement.
- **Moments de vie** : une réclamation multiplie le risque par 3,9, un déménagement par 2,8 et un nouveau véhicule par 2,0, tous significatifs (p < 10⁻⁸). La naissance n'a pas d'effet significatif, ce qui est attendu, car le générateur ne lui en donne pas. Le test ne « trouve » donc pas d'effet là où il n'y en a pas.
- **Segmentation** : la silhouette choisit k = 4, le nombre de profils réels. L'accord avec ces profils est de 0,58 (indice de Rand ajusté) : les profils se chevauchent, comme dans la réalité. Deux variables testées (prime par contrat, nombre d'appels) ont été retirées, car elles ajoutaient du bruit.

**Limites** : sur une vraie base, il faudrait valider le score dans le temps (backtest sur plusieurs dates d'observation) et mesurer l'effet des actions du plan de contact par un groupe témoin.

## Ce que j'ai appris

- **SQL analytique avec DuckDB** : `COUNT(*) FILTER (WHERE …)`, `BOOL_OR`, intervalles de dates et paramètres, pour construire une table de modélisation propre et sans fuite du futur.
- **Gradient boosting (XGBoost, LightGBM)** : réglages clés (profondeur ou nombre de feuilles, taux d'apprentissage, sous-échantillonnage) et pourquoi le boosting ne gagne pas toujours.
- **SHAP** : valeurs de Shapley pour expliquer un modèle d'arbres, et lecture d'une importance globale.
- **Métriques métier** : PR-AUC quand la classe positive est rare (7,8 %), lift du premier décile, score de Brier pour la calibration.
- **CAH + nuées dynamiques** : la démarche classique des études marketing, choix de k par silhouette, comparaison de partitions par l'indice de Rand ajusté.
- **NLP léger** : TF-IDF + NMF pour faire émerger des thèmes sans étiquettes.

## Pistes d'amélioration

- Modèle de souscription (appétence au multi-équipement) en plus de la résiliation.
- Backtest temporel et suivi de la dérive du score.
- Embeddings de phrases pour les verbatims, à la place du TF-IDF.
- Mesurer l'efficacité du plan de contact par un test A/B. L'effectif est déjà calculé par `stats.ab_sample_size` : pour prouver une baisse de 20 % des résiliations, il faut 1 129 clients par groupe dans la tranche la plus risquée (24,4 % de résiliations), contre 4 210 sur l'ensemble du portefeuille (7,8 %).
