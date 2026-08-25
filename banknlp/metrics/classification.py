from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from banknlp.metrics.business import compute_business_metrics, is_critical_intent


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    labels: list[str],
    probabilities: np.ndarray | None = None,
    top_k: int = 3,
    confidence_threshold: float = 0.6,
) -> dict[str, Any]:
    y_true_array = np.asarray(y_true, dtype=int)
    y_pred_array = np.asarray(y_pred, dtype=int)
    true_names = [labels[idx] for idx in y_true_array]
    pred_names = [labels[idx] for idx in y_pred_array]
    report = per_class_report(y_true_array, y_pred_array, labels)

    metrics: dict[str, Any] = {
        "accuracy": float((y_true_array == y_pred_array).mean()) if len(y_true_array) else 0.0,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "confusion_matrix": build_confusion_matrix(y_true_array, y_pred_array, len(labels)),
        "per_class": report,
    }

    if probabilities is not None:
        confidences = np.max(probabilities, axis=1)
        metrics["top_3_accuracy"] = top_k_accuracy(y_true_array, probabilities, k=top_k)
    else:
        confidences = np.ones_like(y_pred_array, dtype=float)
        metrics["top_3_accuracy"] = None

    metrics["business"] = compute_business_metrics(
        true_names,
        pred_names,
        confidences,
        confidence_threshold=confidence_threshold,
    )
    return metrics


def build_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_labels: int,
) -> list[list[int]]:
    matrix = np.zeros((num_labels, num_labels), dtype=int)
    for true_id, pred_id in zip(y_true, y_pred, strict=True):
        matrix[int(true_id), int(pred_id)] += 1
    return matrix.tolist()


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    supports = []
    precisions = []
    recalls = []
    f1s = []
    for label_id, label_name in enumerate(labels):
        true_positive = int(((y_true == label_id) & (y_pred == label_id)).sum())
        false_positive = int(((y_true != label_id) & (y_pred == label_id)).sum())
        false_negative = int(((y_true == label_id) & (y_pred != label_id)).sum())
        support = int((y_true == label_id).sum())
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2 * precision * recall, precision + recall)

        rows[label_name] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support,
        }
        supports.append(support)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    total_support = int(sum(supports))
    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    rows["accuracy"] = accuracy
    rows["macro avg"] = {
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1-score": float(np.mean(f1s)) if f1s else 0.0,
        "support": total_support,
    }
    rows["weighted avg"] = {
        "precision": _weighted_average(precisions, supports),
        "recall": _weighted_average(recalls, supports),
        "f1-score": _weighted_average(f1s, supports),
        "support": total_support,
    }
    return rows


def top_k_accuracy(y_true: np.ndarray, probabilities: np.ndarray, k: int) -> float:
    if len(y_true) == 0:
        return 0.0
    k = max(1, min(int(k), probabilities.shape[1]))
    top_indices = np.argsort(probabilities, axis=1)[:, -k:]
    hits = [int(true_id) in row for true_id, row in zip(y_true, top_indices, strict=True)]
    return float(np.mean(hits))


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _weighted_average(values: list[float], weights: list[int]) -> float:
    total = sum(weights)
    if total == 0:
        return 0.0
    return float(
        np.average(np.asarray(values, dtype=float), weights=np.asarray(weights, dtype=float))
    )


def build_error_analysis(
    texts: list[str] | pd.Series,
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    labels: list[str],
    probabilities: np.ndarray | None = None,
) -> pd.DataFrame:
    y_true_array = np.asarray(y_true, dtype=int)
    y_pred_array = np.asarray(y_pred, dtype=int)
    if probabilities is None:
        confidences = np.ones_like(y_pred_array, dtype=float)
    else:
        confidences = np.max(probabilities, axis=1)

    rows = []
    for text, true_id, pred_id, confidence in zip(
        list(texts), y_true_array, y_pred_array, confidences, strict=True
    ):
        true_label = labels[int(true_id)]
        predicted_label = labels[int(pred_id)]
        is_critical = is_critical_intent(true_label)
        rows.append(
            {
                "text": text,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "confidence": float(confidence),
                "is_critical": is_critical,
                "error_type": classify_error(true_label, predicted_label),
            }
        )
    return pd.DataFrame(rows)


def classify_error(true_label: str, predicted_label: str) -> str:
    if true_label == predicted_label:
        return "correct"
    if is_critical_intent(true_label) and not is_critical_intent(predicted_label):
        return "critical_missed"
    if not is_critical_intent(true_label) and is_critical_intent(predicted_label):
        return "critical_false_alarm"
    if is_critical_intent(true_label) and is_critical_intent(predicted_label):
        return "critical_confusion"
    return "non_critical_confusion"
