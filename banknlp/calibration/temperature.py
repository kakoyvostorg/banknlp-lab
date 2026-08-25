from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class TemperatureScaler:
    temperature: float
    fitted_nll: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be a finite positive scalar")

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return np.asarray(logits, dtype=np.float64) / self.temperature

    def probabilities(self, logits: np.ndarray) -> np.ndarray:
        scaled = self.transform(logits)
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict[str, float | None]:
        return {"temperature": self.temperature, "validation_nll": self.fitted_nll}


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    minimum: float = 0.05,
    maximum: float = 20.0,
    max_iter: int = 100,
) -> TemperatureScaler:
    """Fit one positive global temperature on validation NLL only."""
    logits_tensor = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    labels_tensor = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    if logits_tensor.ndim != 2 or len(logits_tensor) != len(labels_tensor):
        raise ValueError("logits must be [n, classes] and match labels")
    if not len(labels_tensor):
        raise ValueError("temperature fitting requires at least one example")

    log_temperature = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.25, max_iter=max_iter, line_search_fn="strong_wolfe"
    )
    min_log = float(np.log(minimum))
    max_log = float(np.log(maximum))

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        bounded_log_t = torch.clamp(log_temperature, min=min_log, max=max_log)
        loss = functional.cross_entropy(logits_tensor / bounded_log_t.exp(), labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(torch.clamp(log_temperature.detach(), min_log, max_log).exp())
    fitted_nll = float(functional.cross_entropy(logits_tensor / temperature, labels_tensor))
    return TemperatureScaler(temperature=temperature, fitted_nll=fitted_nll)
