from __future__ import annotations

import numpy as np

from banknlp.evaluation.ood import apply_ood_threshold, choose_ood_threshold, evaluate_ood_score


def test_ood_auroc_orientation_on_separable_scores() -> None:
    id_scores = np.asarray([0.95, 0.9, 0.85])
    ood_scores = np.asarray([0.2, 0.1, 0.05])

    metrics = evaluate_ood_score(id_scores, ood_scores, orientation="higher_is_id")

    assert metrics["auroc"] == 1.0
    assert metrics["fpr_at_95_tpr"] == 0.0


def test_ood_threshold_is_selected_on_validation_and_applied_frozen() -> None:
    selected = choose_ood_threshold(
        np.asarray([0.9, 0.8, 0.7]),
        np.asarray([0.3, 0.2, 0.1]),
        orientation="higher_is_id",
        target_ood_recall=2 / 3,
    )
    applied = apply_ood_threshold(
        np.asarray([0.95, 0.85]),
        np.asarray([0.25, 0.15]),
        threshold=float(selected["oriented_threshold"]),
        orientation="higher_is_id",
    )

    assert selected["constraint_satisfied"] is True
    assert applied["id_coverage"] == 1.0
