from __future__ import annotations

from typing import Any

import numpy as np


def selective_point(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
    critical_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    confidences = np.asarray(confidences, dtype=float)
    if not (len(y_true) == len(y_pred) == len(confidences)):
        raise ValueError("labels, predictions, and confidences must have equal length")
    accepted = confidences >= float(threshold)
    correct = y_true == y_pred
    accepted_count = int(accepted.sum())
    coverage = float(accepted.mean()) if len(accepted) else 0.0
    selective_accuracy = float(correct[accepted].mean()) if accepted_count else 1.0
    payload: dict[str, Any] = {
        "threshold": float(threshold),
        "accepted": accepted_count,
        "abstained": int((~accepted).sum()),
        "accepted_correct": int((accepted & correct).sum()),
        "accepted_wrong": int((accepted & ~correct).sum()),
        "coverage": coverage,
        "abstention_rate": 1.0 - coverage,
        "selective_accuracy": selective_accuracy,
        "selective_risk": 1.0 - selective_accuracy,
    }
    if critical_mask is not None:
        critical = np.asarray(critical_mask, dtype=bool)
        if len(critical) != len(y_true):
            raise ValueError("critical_mask must match labels")
        support = int(critical.sum())
        unsafe = int((critical & accepted & ~correct).sum())
        payload.update(
            {
                "critical_support": support,
                "critical_unsafe_count": unsafe,
                "critical_unsafe_rate": unsafe / support if support else 0.0,
            }
        )
    return payload


def risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    critical_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    confidences = np.asarray(confidences, dtype=float)
    thresholds = np.unique(np.concatenate(([0.0], confidences, [np.nextafter(1.0, 2.0)])))
    return [
        selective_point(y_true, y_pred, confidences, float(threshold), critical_mask)
        for threshold in thresholds
    ]


def area_under_risk_coverage(curve: list[dict[str, Any]]) -> float:
    if not curve:
        return 0.0
    ordered = sorted(curve, key=lambda row: float(row["coverage"]))
    coverage = np.asarray([float(row["coverage"]) for row in ordered])
    risk = np.asarray([float(row["selective_risk"]) for row in ordered])
    widths = coverage[1:] - coverage[:-1]
    return float(np.sum(widths * (risk[1:] + risk[:-1]) / 2.0))


def choose_operating_points(curve: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Freeze the two required validation policies, recording constraint violations."""
    if not curve:
        raise ValueError("curve must not be empty")
    return {
        "max_coverage_at_97pct_selective_accuracy": _choose(
            curve, "selective_accuracy", target=0.97, minimum=True
        ),
        "max_coverage_at_5pct_critical_unsafe_rate": _choose(
            curve, "critical_unsafe_rate", target=0.05, minimum=False
        ),
    }


def _choose(
    curve: list[dict[str, Any]], metric: str, *, target: float, minimum: bool
) -> dict[str, Any]:
    if any(metric not in row for row in curve):
        raise ValueError(f"curve does not contain required metric: {metric}")
    feasible = [
        row
        for row in curve
        if (float(row[metric]) >= target if minimum else float(row[metric]) <= target)
    ]
    if feasible:
        selected = max(feasible, key=lambda row: (float(row["coverage"]), -float(row["threshold"])))
        violation = 0.0
        satisfied = True
    else:
        if minimum:
            selected = max(curve, key=lambda row: (float(row[metric]), float(row["coverage"])))
            violation = max(0.0, target - float(selected[metric]))
        else:
            selected = min(curve, key=lambda row: (float(row[metric]), -float(row["coverage"])))
            violation = max(0.0, float(selected[metric]) - target)
        satisfied = False
    return {**selected, "constraint_satisfied": satisfied, "constraint_violation": violation}
