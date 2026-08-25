from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banknlp.data.preprocess import normalize_text
from banknlp.metrics.business import is_critical_intent
from banknlp.models.sklearn_baseline import load_sklearn_model
from banknlp.utils import resolve_device


@dataclass(frozen=True)
class IntentScore:
    label: str
    score: float


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    top_k: list[IntentScore]
    is_critical: bool
    is_uncertain: bool
    latency_ms: float

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "top_k": [score.__dict__ for score in self.top_k],
            "is_critical": self.is_critical,
            "is_uncertain": self.is_uncertain,
            "decision": "escalate" if self.is_uncertain else "accepted",
            "latency_ms": self.latency_ms,
        }


class Predictor(Protocol):
    labels: list[str]
    confidence_threshold: float

    def predict(self, text: str, top_k: int = 3) -> Prediction: ...

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[Prediction]:
        return [self.predict(text, top_k=top_k) for text in texts]


class SklearnPredictor:
    def __init__(
        self,
        model_path: str,
        labels: list[str],
        confidence_threshold: float = 0.6,
    ) -> None:
        self.model = load_sklearn_model(model_path)
        self.labels = labels
        self.confidence_threshold = confidence_threshold

    def predict(self, text: str, top_k: int = 3) -> Prediction:
        started = time.perf_counter()
        normalized = normalize_text(text)
        probabilities = self.model.predict_proba([normalized])[0]
        latency_ms = (time.perf_counter() - started) * 1000
        return build_prediction(
            probabilities, self.labels, top_k, self.confidence_threshold, latency_ms
        )

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[Prediction]:
        started = time.perf_counter()
        normalized = [normalize_text(text) for text in texts]
        probabilities = self.model.predict_proba(normalized)
        elapsed_ms = (time.perf_counter() - started) * 1000
        per_item_latency = elapsed_ms / max(len(texts), 1)
        return [
            build_prediction(row, self.labels, top_k, self.confidence_threshold, per_item_latency)
            for row in probabilities
        ]


class TransformerPredictor:
    def __init__(
        self,
        checkpoint_dir: str,
        labels: list[str],
        confidence_threshold: float = 0.6,
        device: str = "auto",
        max_length: int = 96,
        temperature: float = 1.0,
        model_run_id: str | None = None,
    ) -> None:
        self.labels = labels
        self.confidence_threshold = confidence_threshold
        self.device = resolve_device(device)
        self.max_length = max_length
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.model_run_id = model_run_id
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str, top_k: int = 3) -> Prediction:
        started = time.perf_counter()
        probabilities = self._predict_probabilities([text])[0]
        latency_ms = (time.perf_counter() - started) * 1000
        return build_prediction(
            probabilities, self.labels, top_k, self.confidence_threshold, latency_ms
        )

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[Prediction]:
        started = time.perf_counter()
        probabilities = self._predict_probabilities(texts)
        elapsed_ms = (time.perf_counter() - started) * 1000
        per_item_latency = elapsed_ms / max(len(texts), 1)
        return [
            build_prediction(row, self.labels, top_k, self.confidence_threshold, per_item_latency)
            for row in probabilities
        ]

    def _predict_probabilities(self, texts: list[str]) -> np.ndarray:
        normalized = [normalize_text(text) for text in texts]
        encoded = self.tokenizer(
            normalized,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            outputs = self.model(**encoded)
            probabilities = torch.softmax(outputs.logits / self.temperature, dim=-1)
        return probabilities.detach().cpu().numpy()


def build_prediction(
    probabilities: np.ndarray,
    labels: list[str],
    top_k: int,
    confidence_threshold: float,
    latency_ms: float,
) -> Prediction:
    top_k = max(1, min(int(top_k), len(labels)))
    sorted_indices = np.argsort(probabilities)[::-1][:top_k]
    scores = [
        IntentScore(label=labels[int(index)], score=float(probabilities[int(index)]))
        for index in sorted_indices
    ]
    best = scores[0]
    return Prediction(
        intent=best.label,
        confidence=best.score,
        top_k=scores,
        is_critical=is_critical_intent(best.label),
        is_uncertain=best.score < confidence_threshold,
        latency_ms=float(latency_ms),
    )
