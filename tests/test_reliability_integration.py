from __future__ import annotations

from pathlib import Path

import yaml

from banknlp.evaluation.reliability import evaluate_run
from banknlp.evaluation.report import build_report
from banknlp.experiments.runner import run_experiment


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
