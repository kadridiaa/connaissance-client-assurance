"""`python -m connaissance` : génère les données, lance l'étude et écrit le rapport."""

import warnings
from pathlib import Path

import typer

from . import models, report
from .generate import save
from .pipeline import run

ROOT = Path(__file__).resolve().parents[2]
app = typer.Typer(add_completion=False)


@app.command()
def main(n: int = 6000, seed: int = 0, out: Path = ROOT / "report" / "rapport.html"):
    warnings.filterwarnings("ignore")
    r = run(n, seed)
    save(r["tables"], ROOT / "data")
    r["plan"][["client_id", "segment_nom", "score", "action"]].to_csv(ROOT / "report" / "plan_de_contact.csv",
                                                                     index=False)
    report.write(r, out)
    typer.echo(r["results"].round(3).to_string(index=False))
    X_te, y_te = r["test"]
    low, high = models.lift_interval(y_te, r["fitted"][r["best"]].predict_proba(X_te)[:, 1])
    typer.echo(f"\nLift top 10 % de {r['best']} : intervalle à 95 % [{low:.2f} ; {high:.2f}]")
    typer.echo(f"\nRapport : {out}")


app()
