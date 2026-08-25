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

from banknlp.config import ensure_dir, load_yaml, read_json, write_json  # noqa: E402
from banknlp.data.load import load_processed_data  # noqa: E402
from banknlp.data.preprocess import labels_from_mapping  # noqa: E402
from banknlp.inference.registry import load_predictor_from_config  # noqa: E402
from banknlp.metrics.classification import (  # noqa: E402
    build_error_analysis,
    compute_classification_metrics,
)

app = typer.Typer(help="Evaluate a configured inference model on processed test data.")


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="Path to inference YAML config.")] = Path(
        "configs/inference.yaml"
    ),
) -> None:
    summary = evaluate_from_config(config)
    typer.echo(f"Evaluation complete: {summary}")


def evaluate_from_config(config_path: str | Path) -> dict:
    config = load_yaml(config_path)
    labels = labels_from_mapping(read_json(config["model"]["labels_path"]))
    _, test_df = load_processed_data("data/processed/train.parquet", "data/processed/test.parquet")
    predictor = load_predictor_from_config(config_path)
    predictions = predictor.predict_batch(test_df["text"].astype(str).tolist(), top_k=len(labels))

    pred_ids = np.asarray(
        [labels.index(prediction.intent) for prediction in predictions], dtype=int
    )
    probabilities = np.zeros((len(predictions), len(labels)), dtype=float)
    for row_idx, prediction in enumerate(predictions):
        for score in prediction.top_k:
            probabilities[row_idx, labels.index(score.label)] = score.score

    metrics = compute_classification_metrics(
        y_true=test_df["label_id"].astype(int).to_numpy(),
        y_pred=pred_ids,
        labels=labels,
        probabilities=probabilities,
        top_k=int(config.get("prediction", {}).get("top_k", 3)),
        confidence_threshold=float(config.get("prediction", {}).get("confidence_threshold", 0.6)),
    )
    artifact_dir = ensure_dir(config["model"].get("artifact_dir", "artifacts/evaluation"))
    write_json(artifact_dir / "evaluation_metrics.json", metrics)
    build_error_analysis(
        texts=test_df["text"],
        y_true=test_df["label_id"].astype(int).to_numpy(),
        y_pred=pred_ids,
        labels=labels,
        probabilities=probabilities,
    ).to_csv(artifact_dir / "evaluation_error_analysis.csv", index=False)
    pd.DataFrame([{"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}]).to_csv(
        artifact_dir / "evaluation_summary.csv",
        index=False,
    )
    return {"artifact_dir": str(artifact_dir), "accuracy": metrics["accuracy"]}


if __name__ == "__main__":
    app()
