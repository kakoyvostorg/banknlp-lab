from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.evaluation.reliability import evaluate_registry  # noqa: E402

app = typer.Typer(help="Fit validation-only calibration and selective policies from saved logits.")


@app.command()
def main(
    registry: Annotated[Path, typer.Option(help="Experiment registry CSV.")] = Path(
        "artifacts/experiments.csv"
    ),
) -> None:
    summaries = evaluate_registry(registry)
    typer.echo(f"Evaluated reliability for {len(summaries)} completed run(s).")


if __name__ == "__main__":
    app()
