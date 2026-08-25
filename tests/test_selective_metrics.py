from __future__ import annotations

import numpy as np

from banknlp.calibration.selective import risk_coverage_curve, selective_point


def test_coverage_is_monotone_and_partition_is_complete() -> None:
    labels = np.asarray([0, 1, 1, 0])
    predictions = np.asarray([0, 0, 1, 1])
    confidence = np.asarray([0.95, 0.8, 0.6, 0.3])
    curve = risk_coverage_curve(labels, predictions, confidence)
    coverages = [row["coverage"] for row in curve]

    assert all(left >= right for left, right in zip(coverages, coverages[1:], strict=False))
    for row in curve:
        assert row["accepted"] + row["abstained"] == len(labels)


def test_critical_unsafe_rate_matches_manual_example() -> None:
    point = selective_point(
        y_true=np.asarray([0, 1, 2, 2]),
        y_pred=np.asarray([1, 1, 0, 2]),
        confidences=np.asarray([0.9, 0.8, 0.4, 0.95]),
        threshold=0.5,
        critical_mask=np.asarray([True, False, True, True]),
    )

    assert point["critical_support"] == 3
    assert point["critical_unsafe_count"] == 1
    assert point["critical_unsafe_rate"] == 1 / 3
