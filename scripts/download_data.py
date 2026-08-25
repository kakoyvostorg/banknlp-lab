from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.data.load import download_banking77  # noqa: E402

app = typer.Typer(help="Download and prepare supported datasets.")


@app.command()
def main(
    dataset: Annotated[
        str, typer.Option(help="Dataset name. Currently only 'banking77'.")
    ] = "banking77",
    output: Annotated[Path, typer.Option(help="Output directory.")] = Path("data/processed"),
) -> None:
    if dataset.lower() != "banking77":
        raise typer.BadParameter("Only 'banking77' is supported in the MVP.")
    report = download_banking77(output)
    typer.echo(
        f"Saved BANKING77 to {output} "
        f"({report['num_train']} train, {report['num_test']} test, {report['num_labels']} labels)."
    )


if __name__ == "__main__":
    app()
