from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from banknlp.api.schemas import (
    PredictBatchRequest,
    PredictBatchResponse,
    PredictRequest,
    PredictResponse,
)
from banknlp.config import load_yaml
from banknlp.inference.predictor import Predictor
from banknlp.inference.registry import load_predictor_from_config
from banknlp.monitoring.logging import RequestLogger
from banknlp.monitoring.reports import build_monitoring_report


def create_app(
    predictor: Predictor | None = None,
    request_logger: RequestLogger | None = None,
    config_path: str | Path | None = None,
) -> FastAPI:
    config_path = config_path or os.environ.get("BANKNLP_CONFIG", "configs/inference.yaml")
    config: dict[str, Any] = load_yaml(config_path) if Path(config_path).exists() else {}
    predictor = predictor or load_predictor_from_config(config_path)
    monitoring_config = config.get("monitoring", {})
    request_logger = request_logger or RequestLogger(
        monitoring_config.get("log_path", "artifacts/monitoring/requests.jsonl")
    )
    train_distribution_path = monitoring_config.get("train_distribution_path")

    app = FastAPI(title="BankNLP Lab API", version="0.1.0")
    app.state.predictor = predictor
    app.state.request_logger = request_logger

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_labels": len(app.state.predictor.labels),
            "confidence_threshold": app.state.predictor.confidence_threshold,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> dict[str, Any]:
        prediction = app.state.predictor.predict(request.text, top_k=request.top_k)
        app.state.request_logger.log_prediction(request.text, prediction)
        return prediction.to_dict()

    @app.post("/predict-batch", response_model=PredictBatchResponse)
    def predict_batch(request: PredictBatchRequest) -> dict[str, Any]:
        texts = [item.text for item in request.items]
        predictions = app.state.predictor.predict_batch(texts, top_k=request.top_k)
        for text, prediction in zip(texts, predictions, strict=True):
            app.state.request_logger.log_prediction(text, prediction)
        return {"predictions": [prediction.to_dict() for prediction in predictions]}

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return build_monitoring_report(app.state.request_logger, train_distribution_path)

    return app


def create_unconfigured_app(detail: str = "model loading is explicit") -> FastAPI:
    """Create a lightweight import-safe ASGI app without opening model artifacts."""
    unconfigured = FastAPI(title="BankNLP Lab API", version="0.1.0")

    @unconfigured.get("/health")
    def health_unconfigured() -> dict[str, Any]:
        return {"status": "unconfigured", "detail": detail}

    return unconfigured


# ``scripts/serve.py`` calls ``create_app`` explicitly. Avoid eager checkpoint loading on
# imports performed by tests, tooling, and ASGI discovery; opt in only when required.
if os.environ.get("BANKNLP_AUTOLOAD_MODEL") == "1":  # pragma: no cover - deployment opt-in.
    try:
        app = create_app()
    except Exception as exc:
        app = create_unconfigured_app(str(exc))
else:
    app = create_unconfigured_app()
