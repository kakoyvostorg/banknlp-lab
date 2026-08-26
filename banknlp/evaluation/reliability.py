from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from banknlp.calibration.metrics import calibration_metrics, probabilities_from_logits
from banknlp.calibration.selective import (
    area_under_risk_coverage,
    choose_operating_points,
    risk_coverage_curve,
    selective_point,
)
from banknlp.calibration.temperature import fit_temperature
from banknlp.config import read_json, write_json
from banknlp.data.ids import align_by_example_id
from banknlp.data.preprocess import labels_from_mapping
from banknlp.evaluation.ood import (
    SCORE_ORIENTATION,
    apply_ood_threshold,
    choose_ood_threshold,
    evaluate_ood_score,
    ood_scores,
)
from banknlp.experiments.registry import ExperimentRegistry
from banknlp.metrics.business import CRITICAL_INTENTS


def evaluate_registry(
    registry_path: str | Path = "artifacts/experiments.csv",
) -> list[dict[str, Any]]:
    registry_path = Path(registry_path)
    registry = ExperimentRegistry(registry_path.parent)
    summaries = []
    for row in registry.read_rows():
        if row["status"] != "completed":
            continue
        summaries.append(evaluate_run(Path(row["artifact_dir"])))
    return summaries


def evaluate_run(artifact_dir: str | Path) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    val = _load_logits(artifact_dir / "val_logits.npz")
    labels = labels_from_mapping(read_json(artifact_dir / "labels.json"))
    scaler = fit_temperature(val["logits"], val["labels"])
    raw_val_probabilities = probabilities_from_logits(val["logits"])
    calibrated_val_probabilities = scaler.probabilities(val["logits"])
    if not np.array_equal(
        raw_val_probabilities.argmax(axis=1), calibrated_val_probabilities.argmax(axis=1)
    ):
        raise AssertionError("Global temperature changed argmax")

    critical_mask = np.asarray(
        [labels[int(label_id)] in CRITICAL_INTENTS for label_id in val["labels"]], dtype=bool
    )
    predictions = calibrated_val_probabilities.argmax(axis=1)
    curve = risk_coverage_curve(
        val["labels"], predictions, calibrated_val_probabilities.max(axis=1), critical_mask
    )
    policies = choose_operating_points(curve)
    aurc = area_under_risk_coverage(curve)
    temperature_payload = {
        **scaler.to_dict(),
        "fitted_on": "validation",
        "model_run_id": _run_id(artifact_dir),
    }
    write_json(artifact_dir / "temperature.json", temperature_payload)
    write_json(
        artifact_dir / "selective_policies.json",
        {"fitted_on": "validation", "model_run_id": _run_id(artifact_dir), **policies},
    )
    pd.DataFrame(curve).to_csv(artifact_dir / "risk_coverage.csv", index=False)
    reliability_rows = []
    val_calibration = {}
    for state, probabilities in (
        ("raw", raw_val_probabilities),
        ("calibrated", calibrated_val_probabilities),
    ):
        state_metrics = calibration_metrics(probabilities, val["labels"])
        reliability_rows.extend(
            {"split": "validation", "state": state, **bin_row}
            for bin_row in state_metrics.pop("reliability_bins")
        )
        val_calibration[state] = state_metrics
    pd.DataFrame(reliability_rows).to_csv(artifact_dir / "reliability_bins.csv", index=False)

    result: dict[str, Any] = {
        "run_id": _run_id(artifact_dir),
        "temperature": temperature_payload,
        "validation": {
            "calibration": val_calibration,
            "aurc": aurc,
            "selective_policies": policies,
        },
    }
    test_path = artifact_dir / "test_logits.npz"
    if test_path.exists():
        test = _load_logits(test_path)
        test_probabilities = scaler.probabilities(test["logits"])
        test_predictions = test_probabilities.argmax(axis=1)
        test_critical = np.asarray(
            [labels[int(label_id)] in CRITICAL_INTENTS for label_id in test["labels"]], dtype=bool
        )
        result["test"] = {
            "calibration": {
                "raw": _without_bins(
                    calibration_metrics(probabilities_from_logits(test["logits"]), test["labels"])
                ),
                "calibrated": _without_bins(
                    calibration_metrics(test_probabilities, test["labels"])
                ),
            },
            "selective_policies": {
                name: selective_point(
                    test["labels"],
                    test_predictions,
                    test_probabilities.max(axis=1),
                    float(policy["threshold"]),
                    test_critical,
                )
                for name, policy in policies.items()
            },
        }

    _evaluate_optional_ood(artifact_dir, scaler.temperature, result)
    write_json(artifact_dir / "reliability_metrics.json", result)
    build_inference_bundle(artifact_dir)
    return result


def build_inference_bundle(
    artifact_dir: str | Path,
    *,
    policy_name: str = "max_coverage_at_97pct_selective_accuracy",
) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    temperature = read_json(artifact_dir / "temperature.json")
    policies = read_json(artifact_dir / "selective_policies.json")
    if policy_name not in policies:
        raise KeyError(f"Unknown selective policy: {policy_name}")
    policy = policies[policy_name]
    bundle = {
        "temperature": float(temperature["temperature"]),
        "confidence_threshold": float(policy["threshold"]),
        "selection_policy": policy_name,
        "fitted_on": "validation",
        "model_run_id": str(temperature["model_run_id"]),
    }
    write_json(artifact_dir / "inference_bundle.json", bundle)
    return bundle


def _load_logits(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        required = {"example_ids", "logits", "labels"}
        missing = required - set(payload.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        example_ids = payload["example_ids"].astype(str)
        logits = np.asarray(payload["logits"])
        labels = np.asarray(payload["labels"], dtype=int)
    aligned_logits = align_by_example_id(example_ids, example_ids, logits)
    if len(labels) != len(example_ids):
        raise ValueError(f"{path}: labels and IDs have different lengths")
    return {"example_ids": example_ids, "logits": aligned_logits, "labels": labels}


def _evaluate_optional_ood(artifact_dir: Path, temperature: float, result: dict[str, Any]) -> None:
    config_path = artifact_dir / "config.yaml"
    if not config_path.exists():
        return
    import yaml

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    ood_config = config.get("ood", {})
    ood_validation_path = ood_config.get("validation_logits_path") or (
        artifact_dir / "ood_val_logits.npz"
    )
    ood_test_path = ood_config.get("test_logits_path") or (
        artifact_dir / "ood_test_logits.npz"
    )
    id_validation_path = artifact_dir / "val_logits.npz"
    id_test_path = artifact_dir / "test_logits.npz"
    required_paths = [
        id_validation_path,
        id_test_path,
        Path(ood_validation_path),
        Path(ood_test_path),
    ]
    if any(path is None or not path.exists() for path in required_paths):
        return
    id_validation = _load_logits(id_validation_path)
    id_test = _load_logits(id_test_path)
    ood_validation = _load_logits(Path(ood_validation_path))
    ood_test = _load_logits(Path(ood_test_path))
    result["ood"] = {"threshold_selection_split": "ood_validation", "test_split": "ood_test"}
    for state, divisor in (("raw", 1.0), ("calibrated", temperature)):
        validation_id_scores = ood_scores(id_validation["logits"] / divisor)
        validation_ood_scores = ood_scores(ood_validation["logits"] / divisor)
        test_id_scores = ood_scores(id_test["logits"] / divisor)
        test_ood_scores = ood_scores(ood_test["logits"] / divisor)
        state_result = {}
        for name, orientation in SCORE_ORIENTATION.items():
            operating_point = choose_ood_threshold(
                validation_id_scores[name],
                validation_ood_scores[name],
                orientation=orientation,
            )
            test_operating_point = apply_ood_threshold(
                test_id_scores[name],
                test_ood_scores[name],
                threshold=float(operating_point["oriented_threshold"]),
                orientation=orientation,
            )
            state_result[name] = {
                **evaluate_ood_score(
                    test_id_scores[name], test_ood_scores[name], orientation=orientation
                ),
                "validation_operating_point": operating_point,
                "test_operating_point": test_operating_point,
            }
        result["ood"][state] = state_result


def _run_id(artifact_dir: Path) -> str:
    manifest_path = artifact_dir / "manifest.json"
    if manifest_path.exists():
        return str(read_json(manifest_path)["run_id"])
    return artifact_dir.name


def _without_bins(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.pop("reliability_bins", None)
    return result
