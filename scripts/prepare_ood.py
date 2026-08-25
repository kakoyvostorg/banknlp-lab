from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.data.ood import download_clinc_oos  # noqa: E402

app = typer.Typer(help="Prepare explicit far-OOD validation/test splits.")


@app.command()
def main(
    output: Annotated[Path, typer.Option(help="OOD output directory.")] = Path(
        "data/processed/clinc_oos"
    ),
    revision: Annotated[str, typer.Option(help="Pinned dataset revision.")] = "main",
) -> None:
    typer.echo(download_clinc_oos(output, revision=revision))


if __name__ == "__main__":
    app()
