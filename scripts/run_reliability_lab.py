from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.experiments.runner import run_experiment  # noqa: E402

app = typer.Typer(help="Run one tracked BankNLP Reliability Lab experiment.")


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="Reliability experiment YAML.")],
    smoke: Annotated[
        bool, typer.Option(help="Use the offline synthetic smoke backend and validation only.")
    ] = False,
    allow_test: Annotated[
        bool, typer.Option(help="Allow a config-marked final test evaluation and audit it.")
    ] = False,
    resume: Annotated[bool, typer.Option(help="Skip a completed matching config hash.")] = True,
) -> None:
    result = run_experiment(config, smoke=smoke, allow_test=allow_test, resume=resume)
    typer.echo(result)


if __name__ == "__main__":
    app()
