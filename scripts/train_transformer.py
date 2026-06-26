from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.training.train_transformer import train_transformer_from_config  # noqa: E402

app = typer.Typer(help="Fine-tune transformer with a custom PyTorch training loop.")


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="Path to transformer YAML config.")] = Path(
        "configs/bert.yaml"
    ),
) -> None:
    summary = train_transformer_from_config(config)
    typer.echo(f"Transformer trained: {summary}")


if __name__ == "__main__":
    app()
