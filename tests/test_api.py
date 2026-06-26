from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from banknlp.api.main import create_app
from banknlp.inference.predictor import IntentScore, Prediction
from banknlp.monitoring.logging import RequestLogger


class FakePredictor:
    labels = ["cash_withdrawal", "lost_or_stolen_card"]
    confidence_threshold = 0.6

    def predict(self, text: str, top_k: int = 3) -> Prediction:
        return Prediction(
            intent="lost_or_stolen_card",
            confidence=0.91,
            top_k=[
                IntentScore(label="lost_or_stolen_card", score=0.91),
                IntentScore(label="cash_withdrawal", score=0.09),
            ][:top_k],
            is_critical=True,
            is_uncertain=False,
            latency_ms=1.2,
        )

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[Prediction]:
        return [self.predict(text, top_k=top_k) for text in texts]


def test_api_predict_and_metrics(tmp_path: Path) -> None:
    app = create_app(
        predictor=FakePredictor(),
        request_logger=RequestLogger(tmp_path / "requests.jsonl"),
        config_path=tmp_path / "missing.yaml",
    )
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    response = client.post("/predict", json={"text": "My card was stolen", "top_k": 2})
    assert response.status_code == 200
    payload = response.json()
    assert payload["intent"] == "lost_or_stolen_card"
    assert payload["is_critical"] is True

    batch = client.post(
        "/predict-batch",
        json={"items": [{"text": "stolen card"}, {"text": "block card"}], "top_k": 1},
    )
    assert batch.status_code == 200
    assert len(batch.json()["predictions"]) == 2

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["summary"]["request_count"] == 3
