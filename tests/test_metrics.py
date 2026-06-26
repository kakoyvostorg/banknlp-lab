from __future__ import annotations

import numpy as np

from banknlp.metrics.business import compute_business_metrics
from banknlp.metrics.classification import compute_classification_metrics


def test_business_metrics_capture_critical_misses() -> None:
    metrics = compute_business_metrics(
        true_labels=["lost_or_stolen_card", "cash_withdrawal", "compromised_card"],
        predicted_labels=["cash_withdrawal", "cash_withdrawal", "compromised_card"],
        confidences=[0.9, 0.4, 0.8],
        confidence_threshold=0.6,
    )
    assert metrics["critical_support"] == 2
    assert metrics["critical_recall"] == 0.5
    assert metrics["critical_false_negative_rate"] == 0.5
    assert metrics["uncertain_rate"] == 1 / 3


def test_classification_metrics_include_top_k() -> None:
    labels = ["a", "b", "lost_or_stolen_card"]
    probabilities = np.asarray(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
        ]
    )
    metrics = compute_classification_metrics(
        y_true=[0, 1, 2],
        y_pred=probabilities.argmax(axis=1),
        labels=labels,
        probabilities=probabilities,
        top_k=2,
        confidence_threshold=0.6,
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["top_3_accuracy"] == 1.0
    assert metrics["business"]["critical_recall"] == 1.0
