from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from banknlp.config import ensure_dir, load_yaml, read_json, write_json
from banknlp.data.load import load_processed_data
from banknlp.data.preprocess import labels_from_mapping
from banknlp.metrics.classification import build_error_analysis, compute_classification_metrics
from banknlp.models.sklearn_baseline import (
    SklearnBaselineConfig,
    build_sklearn_pipeline,
    save_sklearn_model,
)
from banknlp.utils import set_seed


def train_sklearn_from_config(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    seed = int(config.get("seed", 42))
    set_seed(seed)

    train_df, test_df = load_processed_data(
        config["data"]["train_path"],
        config["data"]["test_path"],
    )
    labels = labels_from_mapping(read_json(config["data"]["labels_path"]))

    model_config = SklearnBaselineConfig.from_mapping(config.get("model", {}))
    model = build_sklearn_pipeline(model_config)
    model.fit(train_df["text"].tolist(), train_df["label_id"].astype(int).to_numpy())

    probabilities = model.predict_proba(test_df["text"].tolist())
    predictions = probabilities.argmax(axis=1)

    metrics = compute_classification_metrics(
        y_true=test_df["label_id"].astype(int).to_numpy(),
        y_pred=predictions,
        labels=labels,
        probabilities=probabilities,
        top_k=int(config.get("evaluation", {}).get("top_k", 3)),
        confidence_threshold=float(config.get("evaluation", {}).get("confidence_threshold", 0.6)),
    )

    artifact_dir = ensure_dir(config["output"]["artifact_dir"])
    save_sklearn_model(model, artifact_dir / "model.joblib")
    write_json(artifact_dir / "metrics.json", metrics)

    error_analysis = build_error_analysis(
        texts=test_df["text"],
        y_true=test_df["label_id"].astype(int).to_numpy(),
        y_pred=predictions,
        labels=labels,
        probabilities=probabilities,
    )
    error_analysis.to_csv(artifact_dir / "error_analysis.csv", index=False)

    summary = {
        "artifact_dir": str(artifact_dir),
        "num_train": int(len(train_df)),
        "num_test": int(len(test_df)),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "critical_recall": metrics["business"]["critical_recall"],
    }
    pd.DataFrame([summary]).to_csv(artifact_dir / "run_summary.csv", index=False)
    return summary
