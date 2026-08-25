from __future__ import annotations

import numpy as np

from banknlp.calibration.metrics import multiclass_nll, probabilities_from_logits
from banknlp.calibration.temperature import TemperatureScaler, fit_temperature


def test_temperature_is_positive_and_preserves_argmax() -> None:
    logits = np.asarray([[8.0, 1.0, -1.0], [0.0, 4.0, 2.0], [3.0, 1.0, 5.0]])
    labels = np.asarray([0, 2, 2])
    scaler = fit_temperature(logits, labels)

    assert scaler.temperature > 0
    assert np.array_equal(logits.argmax(axis=1), scaler.transform(logits).argmax(axis=1))


def test_temperature_fitting_does_not_worsen_fixture_nll() -> None:
    logits = np.asarray([[10.0, 0.0], [8.0, 0.0], [0.0, 10.0], [0.0, 8.0]])
    labels = np.asarray([0, 1, 1, 0])
    scaler = fit_temperature(logits, labels)
    raw_nll = multiclass_nll(probabilities_from_logits(logits), labels)
    fitted_nll = multiclass_nll(scaler.probabilities(logits), labels)

    assert fitted_nll <= raw_nll + 1e-8


def test_invalid_temperature_is_rejected() -> None:
    try:
        TemperatureScaler(temperature=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero temperature was accepted")
