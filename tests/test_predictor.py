from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from banknlp.inference.predictor import build_prediction
from banknlp.inference.registry import load_predictor_from_config


def test_build_prediction_orders_top_k_and_flags() -> None:
    prediction = build_prediction(
        probabilities=np.asarray([0.1, 0.7, 0.2]),
        labels=["cash_withdrawal", "lost_or_stolen_card", "compromised_card"],
        top_k=2,
        confidence_threshold=0.8,
        latency_ms=12.5,
    )
    assert prediction.intent == "lost_or_stolen_card"
    assert prediction.confidence == 0.7
    assert [score.label for score in prediction.top_k] == [
        "lost_or_stolen_card",
        "compromised_card",
    ]
    assert prediction.is_critical is True
    assert prediction.is_uncertain is True
    assert prediction.latency_ms == 12.5


def test_calibration_bundle_must_match_model_run(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps({"label_to_id": {"a": 0}, "id_to_label": {"0": "a"}}),
        encoding="utf-8",
    )
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "temperature": 2.0,
                "confidence_threshold": 0.8,
                "fitted_on": "validation",
                "model_run_id": "run-b",
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "inference.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "type": "transformer",
                    "checkpoint_dir": "unused",
                    "labels_path": str(labels_path),
                    "run_id": "run-a",
                },
                "prediction": {"calibration_bundle": str(bundle_path)},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="different model run"):
        load_predictor_from_config(config_path)
