from __future__ import annotations

import numpy as np

from banknlp.inference.predictor import build_prediction


def test_build_prediction_orders_top_k_and_flags() -> None:
    prediction = build_prediction(
        probabilities=np.asarray([0.1, 0.7, 0.2]),
        labels=["cash_withdrawal", "lost_or_stolen_card", "compromised_card"],
        top_k=2,
        confidence_threshold=0.8,
        latency_ms=12.5,
    )
    assert prediction.intent == "lost_or_stolen_card"
    assert prediction.confidence == 0.7
    assert [score.label for score in prediction.top_k] == [
        "lost_or_stolen_card",
        "compromised_card",
    ]
    assert prediction.is_critical is True
    assert prediction.is_uncertain is True
    assert prediction.latency_ms == 12.5
