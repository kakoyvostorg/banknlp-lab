from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.data.ids import attach_stable_ids  # noqa: E402
from banknlp.evaluation.robustness import build_robustness_suite  # noqa: E402
from banknlp.experiments.registry import ExperimentRegistry  # noqa: E402

app = typer.Typer(help="Build deterministic final-test perturbations with an audit entry.")


@app.command()
def main(
    input_path: Annotated[Path, typer.Option("--input", help="Official test parquet.")],
    output: Annotated[Path, typer.Option(help="Robustness parquet output.")],
    run_id: Annotated[str, typer.Option(help="Frozen model run ID.")],
    allow_test: Annotated[
        bool, typer.Option(help="Required acknowledgement that this accesses final test data.")
    ] = False,
    seed: Annotated[int, typer.Option(help="Deterministic transformation seed.")] = 42,
) -> None:
    if not allow_test:
        raise typer.BadParameter("--allow-test is required for robustness over official test")
    registry = ExperimentRegistry(Path("artifacts"))
    registry.record_test_access(run_id, "deterministic final-test robustness suite")
    frame = attach_stable_ids(pd.read_parquet(input_path), split="test")
    suite = build_robustness_suite(frame, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    suite.to_parquet(output, index=False)
    typer.echo(
        f"Saved {len(suite)} variants. Manually review at least 50 before reporting results."
    )


if __name__ == "__main__":
    app()
