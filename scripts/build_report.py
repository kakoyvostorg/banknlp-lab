from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.evaluation.report import build_report  # noqa: E402

app = typer.Typer(help="Build the reliability report from registered artifacts.")


@app.command()
def main(
    registry: Annotated[Path, typer.Option(help="Experiment registry CSV.")] = Path(
        "artifacts/experiments.csv"
    ),
    output: Annotated[Path, typer.Option(help="Report output directory.")] = Path("report"),
) -> None:
    typer.echo(build_report(registry, output))


if __name__ == "__main__":
    app()
