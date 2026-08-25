from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def hard_confusion_pairs(
    frame: pd.DataFrame,
    labels: list[str],
    predictions: np.ndarray,
    probabilities: np.ndarray,
    *,
    accepted: np.ndarray | None = None,
    critical_labels: set[str] | None = None,
    max_examples: int = 10,
) -> list[dict[str, Any]]:
    predictions = np.asarray(predictions, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    true_ids = frame["label_id"].to_numpy(dtype=int)
    if not (len(frame) == len(predictions) == len(probabilities)):
        raise ValueError("frame, predictions, and probabilities must align")
    accepted_mask = (
        np.ones(len(frame), dtype=bool) if accepted is None else np.asarray(accepted, dtype=bool)
    )
    top_two = np.sort(probabilities, axis=1)[:, -2:]
    work = frame.copy()
    work["prediction"] = predictions
    work["confidence"] = probabilities.max(axis=1)
    work["margin"] = top_two[:, 1] - top_two[:, 0]
    work["accepted"] = accepted_mask
    work = work[true_ids != predictions]
    rows: list[dict[str, Any]] = []
    for (true_id, predicted_id), group in work.groupby(["label_id", "prediction"]):
        true_name = labels[int(true_id)]
        predicted_name = labels[int(predicted_id)]
        rows.append(
            {
                "true_intent": true_name,
                "predicted_intent": predicted_name,
                "error_count": int(len(group)),
                "mean_confidence": float(group["confidence"].mean()),
                "median_top2_margin": float(group["margin"].median()),
                "selective_capture_rate": float((~group["accepted"]).mean()),
                "true_is_critical": true_name in (critical_labels or set()),
                "predicted_is_critical": predicted_name in (critical_labels or set()),
                "examples": group["text"].astype(str).head(max_examples).tolist(),
            }
        )
    return sorted(rows, key=lambda row: (-row["error_count"], row["true_intent"]))


def disagreement_counts(
    labels: np.ndarray, left_predictions: np.ndarray, right_predictions: np.ndarray
) -> dict[str, int]:
    labels = np.asarray(labels)
    left_correct = np.asarray(left_predictions) == labels
    right_correct = np.asarray(right_predictions) == labels
    return {
        "left_correct_right_wrong": int((left_correct & ~right_correct).sum()),
        "left_wrong_right_correct": int((~left_correct & right_correct).sum()),
        "both_wrong": int((~left_correct & ~right_correct).sum()),
        "both_correct": int((left_correct & right_correct).sum()),
    }
