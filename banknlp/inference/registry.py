from __future__ import annotations

from pathlib import Path

from banknlp.config import load_yaml, read_json
from banknlp.data.preprocess import labels_from_mapping
from banknlp.inference.predictor import Predictor, SklearnPredictor, TransformerPredictor


def load_predictor_from_config(config_path: str | Path) -> Predictor:
    config = load_yaml(config_path)
    model_config = config["model"]
    prediction_config = config.get("prediction", {})
    labels = labels_from_mapping(read_json(model_config["labels_path"]))
    threshold = float(prediction_config.get("confidence_threshold", 0.6))
    temperature = 1.0
    model_run_id = model_config.get("run_id")
    bundle_path = prediction_config.get("calibration_bundle")
    if bundle_path:
        bundle = read_json(bundle_path)
        if bundle.get("fitted_on") != "validation":
            raise ValueError("Calibration bundle must be fitted on validation")
        bundle_run_id = str(bundle.get("model_run_id", ""))
        if model_run_id and str(model_run_id) != bundle_run_id:
            raise ValueError("Calibration bundle belongs to a different model run")
        model_run_id = bundle_run_id
        threshold = float(bundle["confidence_threshold"])
        temperature = float(bundle["temperature"])
    model_type = str(model_config.get("type", "sklearn")).lower()

    if model_type == "sklearn":
        return SklearnPredictor(
            model_path=model_config["model_path"],
            labels=labels,
            confidence_threshold=threshold,
        )
    if model_type == "transformer":
        return TransformerPredictor(
            checkpoint_dir=model_config["checkpoint_dir"],
            labels=labels,
            confidence_threshold=threshold,
            device=str(model_config.get("device", "auto")),
            max_length=int(model_config.get("max_length", 96)),
            temperature=temperature,
            model_run_id=str(model_run_id) if model_run_id else None,
        )
    raise ValueError(f"Unsupported model type: {model_type}")
