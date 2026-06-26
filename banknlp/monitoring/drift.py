from __future__ import annotations

from typing import Any


def intent_distribution_drift(
    train_distribution: dict[str, int],
    inference_distribution: dict[str, int],
) -> dict[str, Any]:
    labels = sorted(set(train_distribution) | set(inference_distribution))
    train_total = sum(train_distribution.values()) or 1
    inference_total = sum(inference_distribution.values()) or 1
    rows = []
    l1_distance = 0.0
    for label in labels:
        train_share = train_distribution.get(label, 0) / train_total
        inference_share = inference_distribution.get(label, 0) / inference_total
        delta = inference_share - train_share
        l1_distance += abs(delta)
        rows.append(
            {
                "label": label,
                "train_share": train_share,
                "inference_share": inference_share,
                "delta": delta,
            }
        )
    return {"l1_distance": l1_distance, "by_label": rows}
