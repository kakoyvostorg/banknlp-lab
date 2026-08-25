from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import read_json, write_json  # noqa: E402
from banknlp.evaluation.robustness import evaluate_robustness_logits  # noqa: E402

app = typer.Typer(help="Evaluate deterministic perturbation logits against clean parents.")


@app.command()
def main(
    clean_logits: Annotated[Path, typer.Option(help="Clean final-test logits NPZ.")],
    transformed_data: Annotated[Path, typer.Option(help="Robustness parquet with parent IDs.")],
    transformed_logits: Annotated[Path, typer.Option(help="Robustness logits NPZ.")],
    inference_bundle: Annotated[Path, typer.Option(help="Frozen validation-fitted bundle JSON.")],
    output: Annotated[Path, typer.Option(help="Machine-readable robustness metrics JSON.")],
) -> None:
    clean = _load_npz(clean_logits)
    transformed = _load_npz(transformed_logits)
    frame = pd.read_parquet(transformed_data)
    bundle = read_json(inference_bundle)
    if bundle.get("fitted_on") != "validation":
        raise ValueError("Inference bundle must be fitted on validation")
    metrics = evaluate_robustness_logits(
        clean["example_ids"],
        clean["logits"],
        frame,
        transformed["example_ids"],
        transformed["logits"],
        temperature=float(bundle["temperature"]),
        confidence_threshold=float(bundle["confidence_threshold"]),
    )
    write_json(output, {"synthetic_perturbations": True, "by_transformation": metrics})
    typer.echo(f"Saved robustness metrics to {output}")


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {"example_ids": payload["example_ids"].astype(str), "logits": payload["logits"]}


if __name__ == "__main__":
    app()
