from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

SCORE_ORIENTATION = {
    "maximum_softmax_probability": "higher_is_id",
    "top1_top2_margin": "higher_is_id",
    "negative_predictive_entropy": "higher_is_id",
    "energy": "higher_is_ood",
}


def ood_scores(logits: np.ndarray) -> dict[str, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must be [n_samples, at_least_two_classes]")
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    ordered = np.sort(probabilities, axis=1)
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)
    logsumexp = logits.max(axis=1) + np.log(
        np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
    )
    return {
        "maximum_softmax_probability": probabilities.max(axis=1),
        "top1_top2_margin": ordered[:, -1] - ordered[:, -2],
        "negative_predictive_entropy": -entropy,
        "energy": -logsumexp,
    }


def evaluate_ood_score(
    id_scores: np.ndarray,
    ood_scores_array: np.ndarray,
    *,
    orientation: str,
) -> dict[str, float | str]:
    id_array = np.asarray(id_scores, dtype=float)
    ood_array = np.asarray(ood_scores_array, dtype=float)
    if orientation not in {"higher_is_id", "higher_is_ood"}:
        raise ValueError("orientation must be 'higher_is_id' or 'higher_is_ood'")
    labels = np.concatenate([np.zeros(len(id_array)), np.ones(len(ood_array))]).astype(int)
    scores = np.concatenate([id_array, ood_array])
    if orientation == "higher_is_id":
        scores = -scores
    auroc = float(roc_auc_score(labels, scores))
    aupr = float(average_precision_score(labels, scores))
    fpr, tpr, _ = roc_curve(labels, scores)
    indices = np.where(tpr >= 0.95)[0]
    fpr95 = float(fpr[indices[0]]) if len(indices) else 1.0
    return {
        "orientation": orientation,
        "auroc": auroc,
        "aupr_ood": aupr,
        "fpr_at_95_tpr": fpr95,
        "id_coverage_at_95_ood_recall": 1.0 - fpr95,
    }


def choose_ood_threshold(
    id_scores: np.ndarray,
    ood_scores_array: np.ndarray,
    *,
    orientation: str,
    target_ood_recall: float = 0.95,
) -> dict[str, float | str | bool]:
    """Choose the highest OOD-oriented validation threshold meeting target recall."""
    if not 0.0 < target_ood_recall <= 1.0:
        raise ValueError("target_ood_recall must be in (0, 1]")
    id_oriented = _orient_as_ood(id_scores, orientation)
    ood_oriented = _orient_as_ood(ood_scores_array, orientation)
    candidates = np.unique(np.concatenate([id_oriented, ood_oriented]))
    feasible = [
        float(threshold)
        for threshold in candidates
        if float((ood_oriented >= threshold).mean()) >= target_ood_recall
    ]
    threshold = max(feasible) if feasible else float(np.min(candidates))
    metrics = apply_ood_threshold(
        id_scores,
        ood_scores_array,
        threshold=threshold,
        orientation=orientation,
    )
    return {
        "orientation": orientation,
        "oriented_threshold": threshold,
        "target_ood_recall": target_ood_recall,
        "validation_ood_recall": metrics["ood_recall"],
        "validation_id_coverage": metrics["id_coverage"],
        "constraint_satisfied": bool(metrics["ood_recall"] >= target_ood_recall),
    }


def apply_ood_threshold(
    id_scores: np.ndarray,
    ood_scores_array: np.ndarray,
    *,
    threshold: float,
    orientation: str,
) -> dict[str, float]:
    id_oriented = _orient_as_ood(id_scores, orientation)
    ood_oriented = _orient_as_ood(ood_scores_array, orientation)
    return {
        "ood_recall": float((ood_oriented >= threshold).mean()),
        "id_coverage": float((id_oriented < threshold).mean()),
    }


def _orient_as_ood(scores: np.ndarray, orientation: str) -> np.ndarray:
    array = np.asarray(scores, dtype=float)
    if orientation == "higher_is_ood":
        return array
    if orientation == "higher_is_id":
        return -array
    raise ValueError("orientation must be 'higher_is_id' or 'higher_is_ood'")


def evaluate_ood_logits(id_logits: np.ndarray, ood_logits_array: np.ndarray) -> dict[str, Any]:
    id_by_name = ood_scores(id_logits)
    ood_by_name = ood_scores(ood_logits_array)
    return {
        name: evaluate_ood_score(
            id_by_name[name], ood_by_name[name], orientation=SCORE_ORIENTATION[name]
        )
        for name in SCORE_ORIENTATION
    }
