"""Rapport HTML autonome (graphiques intégrés) destiné à une équipe marketing."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .models import CATEGORICAL, feature_columns  # noqa: E402

INK, ACCENT, MUTED = "#1d3557", "#e63946", "#a8b3c4"
LABELS = {"demenagement_recent": "Déménagement (6 mois)", "changement_vehicule_recent": "Nouveau véhicule (6 mois)",
          "naissance_12m": "Naissance (12 mois)", "nb_reclamations_12m": "Réclamation (12 mois)"}


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _table(df, fmt=None) -> str:
    df = df.copy()
    for col, f in (fmt or {}).items():
        df[col] = df[col].map(f.format)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def _roc(r) -> str:
    fig, ax = plt.subplots(figsize=(5.2, 4))
    X_te, y_te = r["test"]
    cols = feature_columns(r["table"]) + CATEGORICAL
    for name, pipe in r["fitted"].items():
        fpr, tpr, _ = roc_curve(y_te, pipe.predict_proba(X_te[cols])[:, 1])
        ax.plot(fpr, tpr, lw=2 if name == r["best"] else 1, label=name,
                color=ACCENT if name == r["best"] else None)
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED)
    ax.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbes ROC (échantillon test)")
    ax.legend(frameon=False, fontsize=8)
    return _png(fig)


def _shap(r) -> str:
    imp = r["importance"].head(10)[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.barh(imp.index, imp.values, color=INK)
    ax.set(title=f"Facteurs de résiliation (SHAP, {r['shap_model']})", xlabel="|valeur SHAP| moyenne")
    return _png(fig)


def _signals(r) -> str:
    s = r["signals"]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.barh([LABELS[x] for x in s.signal][::-1], s["risque relatif"][::-1],
            color=[ACCENT if p < 0.05 else MUTED for p in s["p-value"]][::-1])
    ax.axvline(1, color=INK, lw=1)
    ax.set(title="Risque relatif de résiliation (rouge : p < 0,05)", xlabel="× le risque sans le signal")
    return _png(fig)


def _segments(r) -> str:
    p = r["profiles"]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.bar(p["nom"], p["taux_resiliation"] * 100, color=INK)
    ax.set(title="Taux de résiliation par segment", ylabel="%")
    ax.tick_params(axis="x", rotation=15, labelsize=8)
    return _png(fig)


def write(r: dict, out: Path) -> Path:
    t, res, best = r["table"], r["results"], r["best"]
    b = res.iloc[0]
    seg, price = r["segmentation"], r["price"]
    plan = r["plan"]
    actions = plan.action.value_counts().rename_axis("action").reset_index(name="clients")
    top = plan.head(15)[["client_id", "segment_nom", "score", "action"]].rename(
        columns={"client_id": "client", "segment_nom": "segment", "score": "score de risque"})
    css = (f"body{{font:15px/1.55 system-ui,sans-serif;color:{INK};max-width:1000px;margin:auto;padding:24px}}"
           "h1{font-size:30px;margin-bottom:4px}h2{margin-top:36px;border-bottom:2px solid #e6e9ef;padding-bottom:4px}"
           ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;align-items:start}"
           "img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:13.5px}"
           "td,th{border-bottom:1px solid #e6e9ef;padding:6px 8px;text-align:left}"
           f".k{{display:inline-block;margin:0 22px 10px 0}}.k b{{display:block;font-size:26px;color:{ACCENT}}}"
           ".note{color:#5b6b82;font-size:13px}")
    body = f"""
<h1>Connaissance client : qui va résilier, et que faire ?</h1>
<p class="note">Portefeuille de {len(t):,} clients (données synthétiques), observation au 1er octobre 2026,
résiliation mesurée sur 6 mois.</p>
<div><span class="k"><b>{t.resiliation_6m.mean():.1%}</b>taux de résiliation</span>
<span class="k"><b>{b['AUC']:.2f}</b>AUC ({best})</span>
<span class="k"><b>×{b['Lift top 10 %']:.1f}</b>lift sur les 10 % les plus risqués</span>
<span class="k"><b>{seg['k']}</b>segments clients</span></div>

<h2>1. Le score de résiliation</h2>
<p>Quatre modèles comparés sur un échantillon test (30 %, stratifié). Le lift indique combien de fois plus de
résiliés on trouve en appelant les 10 % de clients au score le plus élevé plutôt que des clients au hasard.</p>
{_table(res, {"AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Brier": "{:.3f}", "Lift top 10 %": "{:.2f}"})}
<div class="grid">{_roc(r)}{_shap(r)}</div>

<h2>2. Les moments de vie, signaux faibles</h2>
<p>Test du χ² entre chaque signal et la résiliation. La hausse de prime médiane des résiliés est de
{price['médiane résiliés']:.1f} % contre {price['médiane non résiliés']:.1f} % (Mann-Whitney, p = {price['p-value']:.1e}).</p>
<div class="grid">{_signals(r)}{_table(r["signals"].assign(signal=lambda d: d.signal.map(LABELS))[
    ["signal", "clients concernés", "taux avec", "taux sans", "risque relatif", "p-value"]],
    {"taux avec": "{:.1%}", "taux sans": "{:.1%}", "risque relatif": "{:.2f}", "p-value": "{:.1e}"})}</div>

<h2>3. Les segments</h2>
<p>CAH (Ward) sur un échantillon pour choisir le nombre de segments (silhouette), puis nuées dynamiques (k-means)
initialisées par les centres de la CAH sur toute la base.</p>
<div class="grid">{_segments(r)}{_table(r["profiles"].reset_index()[
    ["nom", "clients", "age", "anciennete", "nb_contrats", "sinistres", "taux_resiliation"]],
    {"taux_resiliation": "{:.1%}"})}</div>

<h2>4. Ce que disent les verbatims</h2>
<p>Thèmes extraits automatiquement (TF-IDF + NMF) : {"; ".join(html.escape(x) for x in r["topics"])}.
Ils entrent dans le score avec une tonalité calculée par lexique.</p>

<h2>5. Plan de contact</h2>
<p>Les 200 clients encore en portefeuille au score le plus élevé, avec l'action correspondant à leur premier
signal explicatif.</p>
<div class="grid">{_table(actions)}{_table(top, {"score de risque": "{:.0%}"})}</div>
<p class="note">Limites : données générées ; sur une base réelle, valider le score dans le temps (backtest sur
plusieurs dates d'observation) et mesurer l'effet des actions par un groupe témoin.</p>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f'<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Connaissance client</title>'
                   f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{css}</style></head>'
                   f"<body>{body}</body></html>", encoding="utf-8")
    return out
