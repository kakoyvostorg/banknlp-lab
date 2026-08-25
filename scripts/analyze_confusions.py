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

from banknlp.calibration.metrics import probabilities_from_logits  # noqa: E402
from banknlp.config import read_json, write_json  # noqa: E402
from banknlp.data.ids import align_by_example_id, attach_stable_ids  # noqa: E402
from banknlp.data.preprocess import labels_from_mapping  # noqa: E402
from banknlp.evaluation.confusion import hard_confusion_pairs  # noqa: E402
from banknlp.experiments.registry import ExperimentRegistry  # noqa: E402
from banknlp.metrics.business import CRITICAL_INTENTS  # noqa: E402

app = typer.Typer(help="Build confidence-aware hard-confusion tables from final-test artifacts.")


@app.command()
def main(
    test_data: Annotated[Path, typer.Option(help="Official BANKING77 test parquet.")],
    logits: Annotated[Path, typer.Option(help="Final-test logits NPZ.")],
    labels_path: Annotated[Path, typer.Option(help="Label mapping JSON.")],
    inference_bundle: Annotated[Path, typer.Option(help="Frozen calibration bundle.")],
    run_id: Annotated[str, typer.Option(help="Model run ID for the audit ledger.")],
    output: Annotated[Path, typer.Option(help="Hard-confusion JSON output.")],
    allow_test: Annotated[bool, typer.Option(help="Required final-test acknowledgement.")] = False,
) -> None:
    if not allow_test:
        raise typer.BadParameter("--allow-test is required for final-test confusion analysis")
    registry = ExperimentRegistry(Path("artifacts"))
    registry.record_test_access(run_id, "hard-confusion analysis from frozen final-test logits")
    frame = attach_stable_ids(pd.read_parquet(test_data), split="test")
    with np.load(logits, allow_pickle=False) as payload:
        aligned_logits = align_by_example_id(
            frame["example_id"].astype(str).tolist(),
            payload["example_ids"].astype(str),
            payload["logits"],
        )
    bundle = read_json(inference_bundle)
    if bundle.get("model_run_id") != run_id or bundle.get("fitted_on") != "validation":
        raise ValueError("Inference bundle does not match this validation-fitted model run")
    probabilities = probabilities_from_logits(aligned_logits / float(bundle["temperature"]))
    accepted = probabilities.max(axis=1) >= float(bundle["confidence_threshold"])
    labels = labels_from_mapping(read_json(labels_path))
    rows = hard_confusion_pairs(
        frame,
        labels,
        probabilities.argmax(axis=1),
        probabilities,
        accepted=accepted,
        critical_labels=CRITICAL_INTENTS,
    )
    write_json(output, {"run_id": run_id, "pairs": rows})
    typer.echo(f"Saved {len(rows)} hard-confusion pairs to {output}")


if __name__ == "__main__":
    app()
