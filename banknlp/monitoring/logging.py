from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from banknlp.config import ensure_dir
from banknlp.inference.predictor import Prediction
from banknlp.metrics.business import summarize_inference_events


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RequestLogger:
    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        ensure_dir(self.log_path.parent)

    def log_prediction(self, text: str, prediction: Prediction) -> dict[str, Any]:
        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "text_hash": hash_text(text),
            "predicted_intent": prediction.intent,
            "confidence": prediction.confidence,
            "is_critical": prediction.is_critical,
            "is_uncertain": prediction.is_uncertain,
            "latency_ms": prediction.latency_ms,
        }
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def read_events(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        events = []
        with self.log_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        return events

    def summarize(self) -> dict[str, Any]:
        return summarize_inference_events(self.read_events())
