from __future__ import annotations

import copy
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from banknlp.config import ensure_dir, read_json, write_json
from banknlp.data.ids import attach_stable_ids
from banknlp.data.load import BANKING77_LABELS
from banknlp.data.preprocess import (
    build_label_mapping,
    labels_from_mapping,
    preprocess_frame,
    validate_columns,
)
from banknlp.data.splits import stratified_train_validation_split
from banknlp.experiments.registry import ExperimentRegistry, resolved_dataset_revision
from banknlp.metrics.classification import compute_classification_metrics
from banknlp.models.sklearn_baseline import (
    SklearnBaselineConfig,
    build_sklearn_pipeline,
    save_sklearn_model,
)
from banknlp.utils import set_seed


def run_baseline_experiment(
    config: dict[str, Any],
    *,
    smoke: bool,
    allow_test: bool,
    resume: bool,
) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    set_seed(seed)
    test_requested = bool(config.get("evaluation", {}).get("evaluate_test", False))
    labels, train_df, val_df, test_df = _prepare_baseline_data(
        config, seed=seed, smoke=smoke, load_test=test_requested and allow_test
    )
    tracking_config = copy.deepcopy(config)
    tracking_config["_runtime"] = {"smoke": smoke, "test_enabled": allow_test}
    registry = ExperimentRegistry(
        Path(config.get("tracking", {}).get("artifact_root", "artifacts"))
    )
    row, skipped = registry.start(
        tracking_config,
        model_name=str(config.get("experiment", {}).get("name", "tfidf_logreg")),
        seed=seed,
        dataset_revision=resolved_dataset_revision(config),
        device="cpu",
        precision="float64",
        resume=resume,
    )
    if skipped:
        return {"run_id": row["run_id"], "status": "completed", "skipped": True}
    run_id = row["run_id"]
    artifact_dir = Path(row["artifact_dir"])
    try:
        model_config = SklearnBaselineConfig.from_mapping(config.get("model", {}))
        model = build_sklearn_pipeline(model_config)
        started = time.perf_counter()
        model.fit(train_df["text"].tolist(), train_df["label_id"].to_numpy(dtype=int))
        train_time_seconds = time.perf_counter() - started
        checkpoint_dir = ensure_dir(artifact_dir / "checkpoint")
        save_sklearn_model(model, checkpoint_dir / "model.joblib")
        write_json(artifact_dir / "labels.json", build_label_mapping(labels))
        val_probabilities = model.predict_proba(val_df["text"].tolist())
        val_logits = np.log(np.clip(val_probabilities, 1e-12, 1.0))
        _save_baseline_logits(artifact_dir / "val_logits.npz", val_df, val_logits)
        val_metrics = compute_classification_metrics(
            val_df["label_id"].to_numpy(dtype=int),
            val_probabilities.argmax(axis=1),
            labels,
            probabilities=val_probabilities,
            top_k=int(config.get("evaluation", {}).get("top_k", 3)),
            confidence_threshold=float(
                config.get("evaluation", {}).get("confidence_threshold", 0.6)
            ),
        )
        classifier = model.named_steps["classifier"]
        parameter_count = int(classifier.coef_.size + classifier.intercept_.size)
        metadata = {
            "model_name": "tfidf_logistic_regression",
            "total_parameters": parameter_count,
            "trainable_parameters": parameter_count,
            "trainable_percentage": 100.0,
            "smoke_backend": smoke,
            "exclude_from_research_results": smoke,
        }
        write_json(artifact_dir / "model_metadata.json", metadata)
        pd.DataFrame(
            [
                {
                    "epoch": 1,
                    "train_time_seconds": train_time_seconds,
                    "val_macro_f1": val_metrics["macro_f1"],
                }
            ]
        ).to_csv(artifact_dir / "training_log.csv", index=False)
        metrics: dict[str, Any] = {
            "run_id": run_id,
            "status": "smoke" if smoke else "validation_complete",
            "selection_split": "validation",
            "train_time_seconds": train_time_seconds,
            "peak_vram_mb": 0.0,
            "model": metadata,
            "validation": val_metrics,
        }
        if test_requested and not allow_test:
            metrics["test"] = {"status": "blocked", "reason": "--allow-test was not provided"}
        elif test_requested and allow_test:
            if smoke or test_df is None:
                raise ValueError("Smoke runs never evaluate official test data")
            registry.record_test_access(run_id, "frozen final baseline evaluation")
            test_probabilities = model.predict_proba(test_df["text"].tolist())
            _save_baseline_logits(
                artifact_dir / "test_logits.npz",
                test_df,
                np.log(np.clip(test_probabilities, 1e-12, 1.0)),
            )
            metrics["test"] = compute_classification_metrics(
                test_df["label_id"].to_numpy(dtype=int),
                test_probabilities.argmax(axis=1),
                labels,
                probabilities=test_probabilities,
                top_k=int(config.get("evaluation", {}).get("top_k", 3)),
                confidence_threshold=float(
                    config.get("evaluation", {}).get("confidence_threshold", 0.6)
                ),
            )
        write_json(artifact_dir / "metrics.json", metrics)
        registry.finish(run_id)
        return {
            "run_id": run_id,
            "status": "completed",
            "skipped": False,
            "artifact_dir": str(artifact_dir),
            "smoke": smoke,
            "best_val_macro_f1": val_metrics["macro_f1"],
        }
    except BaseException as exc:
        error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        (artifact_dir / "stderr.log").write_text(error_text, encoding="utf-8")
        registry.finish(run_id, status="failed", error=str(exc))
        raise


def _prepare_baseline_data(
    config: dict[str, Any], *, seed: int, smoke: bool, load_test: bool
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    split_seed = int(config.get("data", {}).get("split_seed", seed))
    if smoke:
        labels = list(BANKING77_LABELS)
        rows = [
            {
                "text": f"synthetic baseline smoke {variant} {label}",
                "label_id": label_id,
                "label_name": label,
                "split": "train",
                "original_index": label_id * 2 + variant,
            }
            for label_id, label in enumerate(labels)
            for variant in range(2)
        ]
        full = attach_stable_ids(pd.DataFrame(rows), split="train")
        train_df, val_df = stratified_train_validation_split(full, 0.5, split_seed)
        return labels, train_df, val_df, None
    data_config = config["data"]
    labels = labels_from_mapping(read_json(data_config["labels_path"]))
    full_train = preprocess_frame(pd.read_parquet(data_config["train_path"]))
    validate_columns(full_train)
    full_train = attach_stable_ids(full_train, split="train")
    train_df, val_df = stratified_train_validation_split(
        full_train, float(data_config.get("validation_size", 0.1)), split_seed
    )
    test_df = None
    if load_test:
        test_df = preprocess_frame(pd.read_parquet(data_config["test_path"]))
        validate_columns(test_df)
        test_df = attach_stable_ids(test_df, split="test")
    return labels, train_df, val_df, test_df


def _save_baseline_logits(path: Path, frame: pd.DataFrame, logits: np.ndarray) -> None:
    np.savez_compressed(
        path,
        example_ids=frame["example_id"].to_numpy(dtype="U64"),
        logits=logits,
        labels=frame["label_id"].to_numpy(dtype=int),
    )
