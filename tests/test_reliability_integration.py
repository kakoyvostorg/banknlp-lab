from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from banknlp.config import write_json
from banknlp.data.preprocess import build_label_mapping
from banknlp.evaluation.reliability import evaluate_run
from banknlp.evaluation.report import build_report
from banknlp.experiments.runner import _prepare_data, run_experiment


def test_training_seed_does_not_change_frozen_data_split(tmp_path: Path) -> None:
    labels = ["alpha", "beta", "gamma"]
    frame = pd.DataFrame(
        [
            {
                "text": f"example {label} {index}",
                "label_id": label_id,
                "label_name": label,
                "split": "train",
            }
            for label_id, label in enumerate(labels)
            for index in range(20)
        ]
    )
    train_path = tmp_path / "train.parquet"
    labels_path = tmp_path / "labels.json"
    frame.to_parquet(train_path, index=False)
    write_json(labels_path, build_label_mapping(labels))
    config = {
        "data": {
            "train_path": str(train_path),
            "labels_path": str(labels_path),
            "validation_size": 0.2,
            "split_seed": 42,
        }
    }

    _, train_42, val_42, _ = _prepare_data(
        config, seed=42, smoke=False, load_test=False
    )
    _, train_43, val_43, _ = _prepare_data(
        config, seed=43, smoke=False, load_test=False
    )

    assert train_42["example_id"].tolist() == train_43["example_id"].tolist()
    assert val_42["example_id"].tolist() == val_43["example_id"].tolist()


def test_smoke_training_creates_bundle_resumes_and_builds_report(tmp_path: Path) -> None:
    config = {
        "seed": 42,
        "experiment": {"name": "student_kd_smoke", "type": "student_kd"},
        "model": {"pretrained_model_name": "unused-in-smoke", "max_length": 24},
        "training": {"learning_rate": 0.001},
        "distillation": {"alpha_ce": 0.5, "temperature": 2.0},
        "evaluation": {"evaluate_test": False},
        "tracking": {"artifact_root": str(tmp_path / "artifacts")},
    }
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    first = run_experiment(config_path, smoke=True)
    artifact_dir = Path(first["artifact_dir"])

    for relative in (
        "config.yaml",
        "manifest.json",
        "training_log.csv",
        "val_logits.npz",
        "metrics.json",
        "checkpoint/pytorch_model.bin",
        "teacher_train_logits.npz",
    ):
        assert (artifact_dir / relative).exists()
    reliability = evaluate_run(artifact_dir)
    assert reliability["temperature"]["fitted_on"] == "validation"

    resumed = run_experiment(config_path, smoke=True)
    assert resumed["skipped"] is True
    summary = build_report(tmp_path / "artifacts/experiments.csv", tmp_path / "report")
    assert summary["smoke_runs_excluded"] == 1
    assert (tmp_path / "report/tables/smoke_runs.csv").exists()


def test_baseline_uses_the_same_smoke_artifact_protocol(tmp_path: Path) -> None:
    config = {
        "seed": 42,
        "experiment": {"name": "baseline_smoke", "type": "baseline"},
        "model": {"min_df": 1, "max_iter": 100, "max_features": 200},
        "evaluation": {"evaluate_test": False},
        "tracking": {"artifact_root": str(tmp_path / "artifacts")},
    }
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = run_experiment(config_path, smoke=True)
    artifact_dir = Path(result["artifact_dir"])

    assert (artifact_dir / "checkpoint/model.joblib").exists()
    assert (artifact_dir / "val_logits.npz").exists()
    assert (artifact_dir / "metrics.json").exists()
