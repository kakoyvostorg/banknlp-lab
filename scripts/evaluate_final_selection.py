from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.calibration.metrics import probabilities_from_logits  # noqa: E402
from banknlp.config import load_yaml, read_json, write_json  # noqa: E402
from banknlp.data.ids import attach_stable_ids  # noqa: E402
from banknlp.data.preprocess import (  # noqa: E402
    labels_from_mapping,
    preprocess_frame,
    validate_columns,
)
from banknlp.experiments.registry import ExperimentRegistry  # noqa: E402
from banknlp.experiments.runner import refresh_artifact_manifest  # noqa: E402
from banknlp.metrics.classification import compute_classification_metrics  # noqa: E402
from scripts.export_logits import export_aligned_logits  # noqa: E402


def main(selection_path: Path, test_path: Path, device: str) -> None:
    selection = load_yaml(selection_path)
    if selection.get("status") != "frozen_for_final_test":
        raise RuntimeError("Final selection must be frozen before test access")
    registry = ExperimentRegistry(Path("artifacts"))
    test_frame: pd.DataFrame | None = None
    summaries = []
    for role, selected in selection["models"].items():
        run_id = str(selected["run_id"])
        artifact_dir = Path("artifacts/runs") / run_id
        output = artifact_dir / "test_logits.npz"
        if not (artifact_dir / "inference_bundle.json").is_file():
            raise RuntimeError(f"Validation-fitted policy is missing for {run_id}")
        if not output.is_file():
            registry.record_test_access(run_id, "one-pass frozen final-selection evaluation")
            if role == "baseline":
                if test_frame is None:
                    test_frame = _load_test_frame(test_path)
                _export_baseline(artifact_dir, test_frame, output)
            else:
                export_aligned_logits(
                    checkpoint=artifact_dir / "checkpoint",
                    input_path=test_path,
                    output=output,
                    device=device,
                    batch_size=64,
                )
        metrics = _update_test_metrics(artifact_dir, output)
        registry.annotate_manifest(
            run_id,
            final_evaluation={
                "selection_file": str(selection_path),
                "test_logits": str(output),
                "test_loaded": True,
            },
        )
        refresh_artifact_manifest(artifact_dir)
        summaries.append({"role": role, "run_id": run_id, **metrics})
    write_json("artifacts/final_test_summary.json", {"selection": str(selection_path), "models": summaries})


def _load_test_frame(test_path: Path) -> pd.DataFrame:
    frame = preprocess_frame(pd.read_parquet(test_path))
    validate_columns(frame)
    return attach_stable_ids(frame, split="test")


def _export_baseline(artifact_dir: Path, frame: pd.DataFrame, output: Path) -> None:
    model = joblib.load(artifact_dir / "checkpoint/model.joblib")
    probabilities = model.predict_proba(frame["text"].tolist())
    np.savez_compressed(
        output,
        example_ids=frame["example_id"].to_numpy(dtype="U64"),
        logits=np.log(np.clip(probabilities, 1e-12, 1.0)),
        labels=frame["label_id"].to_numpy(dtype=int),
    )


def _update_test_metrics(artifact_dir: Path, logits_path: Path) -> dict[str, Any]:
    with np.load(logits_path, allow_pickle=False) as payload:
        logits = np.asarray(payload["logits"])
        targets = np.asarray(payload["labels"], dtype=int)
    probabilities = probabilities_from_logits(logits)
    labels = labels_from_mapping(read_json(artifact_dir / "labels.json"))
    test_metrics = compute_classification_metrics(
        targets,
        probabilities.argmax(axis=1),
        labels,
        probabilities=probabilities,
    )
    metrics = read_json(artifact_dir / "metrics.json")
    metrics["test"] = test_metrics
    write_json(artifact_dir / "metrics.json", metrics)
    return {
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "critical_recall": test_metrics["business"]["critical_recall"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a frozen model selection once on test.")
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("configs/reliability/final_selection.yaml"),
    )
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()
    main(arguments.selection, arguments.test, arguments.device)
