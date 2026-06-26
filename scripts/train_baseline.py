from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.training.train_sklearn import train_sklearn_from_config  # noqa: E402

app = typer.Typer(help="Train TF-IDF + LogisticRegression baseline.")


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="Path to baseline YAML config.")] = Path(
        "configs/baseline.yaml"
    ),
) -> None:
    summary = train_sklearn_from_config(config)
    typer.echo(f"Baseline trained: {summary}")


if __name__ == "__main__":
    app()
