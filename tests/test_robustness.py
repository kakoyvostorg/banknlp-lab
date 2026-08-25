from __future__ import annotations

import numpy as np
import pandas as pd

from banknlp.evaluation.robustness import build_robustness_suite, evaluate_robustness_logits


def test_robustness_suite_is_deterministic_and_one_transform_at_a_time() -> None:
    frame = pd.DataFrame(
        {
            "example_id": ["parent"],
            "text": ["Please reverse card payment 123, it is not mine!"],
            "label_id": [3],
            "label_name": ["card_payment_not_recognised"],
            "split": ["test"],
        }
    )
    first = build_robustness_suite(frame, seed=42)
    second = build_robustness_suite(frame, seed=42)

    assert first.equals(second)
    assert len(first) == 4
    assert first["transformation"].nunique() == 4
    assert all("123" in text for text in first["text"])


def test_robustness_metrics_align_perturbations_to_clean_parents() -> None:
    transformed = pd.DataFrame(
        {
            "example_id": ["ta", "tb"],
            "parent_example_id": ["a", "b"],
            "label_id": [0, 1],
            "transformation": ["safe_typo", "safe_typo"],
        }
    )
    metrics = evaluate_robustness_logits(
        clean_example_ids=np.asarray(["a", "b"]),
        clean_logits=np.asarray([[4.0, 0.0], [0.0, 4.0]]),
        transformed_frame=transformed,
        transformed_example_ids=np.asarray(["tb", "ta"]),
        transformed_logits=np.asarray([[0.0, 3.0], [0.0, 3.0]]),
        temperature=1.0,
        confidence_threshold=0.9,
    )

    assert metrics["safe_typo"]["clean_accuracy"] == 1.0
    assert metrics["safe_typo"]["perturbed_accuracy"] == 0.5
    assert metrics["safe_typo"]["absolute_degradation"] == 0.5
