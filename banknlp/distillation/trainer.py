from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from banknlp.data.ids import align_by_example_id
from banknlp.distillation.loss import distillation_loss


@dataclass(frozen=True)
class CachedTeacherLogits:
    example_ids: np.ndarray
    logits: np.ndarray
    labels: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> CachedTeacherLogits:
        with np.load(path, allow_pickle=False) as payload:
            required = {"example_ids", "logits", "labels"}
            missing = required - set(payload.files)
            if missing:
                raise ValueError(f"Teacher cache is missing arrays: {sorted(missing)}")
            return cls(
                example_ids=payload["example_ids"].astype(str),
                logits=np.asarray(payload["logits"]),
                labels=np.asarray(payload["labels"], dtype=int),
            )

    def aligned(self, example_ids: list[str], labels: np.ndarray) -> np.ndarray:
        # A shuffled DataLoader asks for one minibatch while the cache contains the
        # complete training split. Extra cache rows are expected; missing batch IDs
        # and duplicate IDs must still fail fast.
        logits = align_by_example_id(
            example_ids, self.example_ids, self.logits, allow_extra=True
        )
        cached_labels = align_by_example_id(
            example_ids, self.example_ids, self.labels, allow_extra=True
        )
        labels_array = np.asarray(labels, dtype=int)
        if not np.array_equal(cached_labels, labels_array):
            raise ValueError("Teacher-logit labels do not match hard labels after ID alignment")
        return logits


def compute_cached_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_labels: torch.Tensor,
    *,
    alpha_ce: float,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return distillation_loss(
        student_logits,
        teacher_logits.to(device=student_logits.device, dtype=student_logits.dtype),
        hard_labels,
        alpha_ce=alpha_ce,
        temperature=temperature,
    )
