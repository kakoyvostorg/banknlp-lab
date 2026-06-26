from __future__ import annotations

import numpy as np


def confidence_coverage_curve(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    confidences: list[float] | np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict[str, float]]:
    thresholds = thresholds or [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    confidence_array = np.asarray(confidences, dtype=float)
    rows = []
    for threshold in thresholds:
        covered = confidence_array >= threshold
        coverage = float(covered.mean()) if len(covered) else 0.0
        if covered.any():
            accuracy = float((y_true_array[covered] == y_pred_array[covered]).mean())
        else:
            accuracy = 0.0
        rows.append({"threshold": float(threshold), "coverage": coverage, "accuracy": accuracy})
    return rows
