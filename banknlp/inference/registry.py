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
        )
    raise ValueError(f"Unsupported model type: {model_type}")
