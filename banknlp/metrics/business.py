from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

CRITICAL_INTENTS = {
    "lost_or_stolen_card",
    "compromised_card",
    "cash_withdrawal_not_recognised",
    "direct_debit_payment_not_recognised",
    "card_payment_not_recognised",
    "verify_source_of_funds",
    "unable_to_verify_identity",
}


def is_critical_intent(label: str) -> bool:
    return label in CRITICAL_INTENTS


def compute_business_metrics(
    true_labels: list[str],
    predicted_labels: list[str],
    confidences: list[float] | np.ndarray,
    confidence_threshold: float,
    latencies_ms: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have the same length.")
    confidences_array = np.asarray(confidences, dtype=float)
    if len(confidences_array) != len(true_labels):
        raise ValueError("confidences must have the same length as labels.")

    critical_mask = np.asarray([is_critical_intent(label) for label in true_labels], dtype=bool)
    predicted_critical_mask = np.asarray(
        [is_critical_intent(label) for label in predicted_labels], dtype=bool
    )
    correct_mask = np.asarray(
        [true == predicted for true, predicted in zip(true_labels, predicted_labels, strict=True)],
        dtype=bool,
    )

    critical_total = int(critical_mask.sum())
    critical_hits = int((critical_mask & correct_mask).sum())
    critical_false_negatives = int((critical_mask & ~predicted_critical_mask).sum())

    uncertain_mask = confidences_array < confidence_threshold
    covered_mask = ~uncertain_mask

    payload: dict[str, Any] = {
        "critical_recall": _safe_divide(critical_hits, critical_total),
        "critical_false_negative_rate": _safe_divide(critical_false_negatives, critical_total),
        "critical_support": critical_total,
        "uncertain_rate": float(uncertain_mask.mean()) if len(uncertain_mask) else 0.0,
        "coverage": float(covered_mask.mean()) if len(covered_mask) else 0.0,
        "mean_confidence": float(confidences_array.mean()) if len(confidences_array) else 0.0,
    }

    if latencies_ms is not None and len(latencies_ms) > 0:
        latencies_array = np.asarray(latencies_ms, dtype=float)
        payload.update(
            {
                "p50_latency_ms": float(np.percentile(latencies_array, 50)),
                "p95_latency_ms": float(np.percentile(latencies_array, 95)),
            }
        )

    return payload


def summarize_inference_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {
            "request_count": 0,
            "mean_confidence": 0.0,
            "uncertain_rate": 0.0,
            "intent_distribution": {},
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }

    confidences = np.asarray([float(event["confidence"]) for event in events], dtype=float)
    uncertain = np.asarray([bool(event["is_uncertain"]) for event in events], dtype=bool)
    latencies = np.asarray([float(event["latency_ms"]) for event in events], dtype=float)
    intents = Counter(str(event["predicted_intent"]) for event in events)
    return {
        "request_count": len(events),
        "mean_confidence": float(confidences.mean()),
        "uncertain_rate": float(uncertain.mean()),
        "intent_distribution": dict(intents.most_common()),
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
    }


def _safe_divide(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)
