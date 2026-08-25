from __future__ import annotations

from typing import Any

import numpy as np


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("logits must have shape [n_samples, n_classes]")
    shifted = array - np.max(array, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def multiclass_nll(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities = _validate_probabilities(probabilities, labels)
    labels = np.asarray(labels, dtype=int)
    chosen = probabilities[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(chosen, 1e-12, 1.0)).mean())


def multiclass_brier(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities = _validate_probabilities(probabilities, labels)
    labels = np.asarray(labels, dtype=int)
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.sum((probabilities - one_hot) ** 2, axis=1).mean())


def reliability_bins(
    probabilities: np.ndarray, labels: np.ndarray, *, n_bins: int = 15
) -> list[dict[str, float | int]]:
    probabilities = _validate_probabilities(probabilities, labels)
    labels = np.asarray(labels, dtype=int)
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if index == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)
        count = int(mask.sum())
        rows.append(
            {
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "count": count,
                "accuracy": float((predictions[mask] == labels[mask]).mean()) if count else 0.0,
                "mean_confidence": float(confidences[mask].mean()) if count else 0.0,
            }
        )
    return rows


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, *, n_bins: int = 15
) -> float:
    rows = reliability_bins(probabilities, labels, n_bins=n_bins)
    total = max(sum(int(row["count"]) for row in rows), 1)
    return float(
        sum(
            int(row["count"]) / total * abs(float(row["accuracy"]) - float(row["mean_confidence"]))
            for row in rows
        )
    )


def calibration_metrics(
    probabilities: np.ndarray, labels: np.ndarray, *, n_bins: int = 15
) -> dict[str, Any]:
    probabilities = _validate_probabilities(probabilities, labels)
    labels = np.asarray(labels, dtype=int)
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    accuracy = float((predictions == labels).mean()) if len(labels) else 0.0
    mean_confidence = float(confidences.mean()) if len(confidences) else 0.0
    return {
        "nll": multiclass_nll(probabilities, labels),
        "brier": multiclass_brier(probabilities, labels),
        "ece": expected_calibration_error(probabilities, labels, n_bins=n_bins),
        "mean_confidence": mean_confidence,
        "accuracy_confidence_gap": mean_confidence - accuracy,
        "reliability_bins": reliability_bins(probabilities, labels, n_bins=n_bins),
    }


def _validate_probabilities(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    array = np.asarray(probabilities, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=int)
    if array.ndim != 2 or len(array) != len(labels_array):
        raise ValueError("probabilities must be [n, classes] and match labels")
    if len(labels_array) == 0:
        raise ValueError("metrics require at least one example")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError("probabilities must be finite and non-negative")
    if not np.allclose(array.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("probability rows must sum to one")
    if labels_array.min() < 0 or labels_array.max() >= array.shape[1]:
        raise ValueError("labels are outside the class range")
    return array
