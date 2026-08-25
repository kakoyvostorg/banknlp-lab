from __future__ import annotations

from pathlib import Path

import pytest

from banknlp.config import load_yaml
from banknlp.experiments.protocol import (
    validate_cloud_preflight,
    validate_experiment_config,
)
from scripts.preflight_cloud_training import CONFIG_PATHS, JOB_PATH, PROTOCOL_PATH


def test_repository_cloud_preflight_is_frozen_and_test_sealed() -> None:
    result = validate_cloud_preflight(PROTOCOL_PATH, CONFIG_PATHS, JOB_PATH)

    assert result["status"] == "passed"
    assert result["test_evaluation_enabled"] is False
    assert result["instance_type"] == "gt4.1"
    assert len(result["protocol_sha256"]) == 64

    recovery = validate_cloud_preflight(
        PROTOCOL_PATH, CONFIG_PATHS, Path("jobs/resume_t4.yaml")
    )
    assert recovery["status"] == "passed"


def test_frozen_protocol_rejects_training_time_test_access() -> None:
    protocol = load_yaml(PROTOCOL_PATH)
    config = load_yaml(Path("configs/reliability/student.yaml"))
    config["evaluation"]["evaluate_test"] = True

    errors = validate_experiment_config(config, protocol)

    assert "evaluation.evaluate_test must remain false during cloud training" in errors


def test_frozen_protocol_rejects_mutable_model_revision() -> None:
    protocol = load_yaml(PROTOCOL_PATH)
    config = load_yaml(Path("configs/reliability/teacher.yaml"))
    config["model"]["pretrained_model_revision"] = "main"

    errors = validate_experiment_config(config, protocol)

    assert any("exact 40-character commit hash" in error for error in errors)


def test_frozen_protocol_requires_explicit_split_seed() -> None:
    protocol = load_yaml(PROTOCOL_PATH)
    config = load_yaml(Path("configs/reliability/student.yaml"))
    config["data"].pop("split_seed")

    errors = validate_experiment_config(config, protocol)

    assert any("data.split_seed" in error for error in errors)


def test_preflight_raises_on_missing_experiment_config() -> None:
    with pytest.raises(ValueError, match="missing frozen experiment configs"):
        validate_cloud_preflight(PROTOCOL_PATH, CONFIG_PATHS[:-1], JOB_PATH)
