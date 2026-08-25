from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional

from banknlp.distillation.loss import distillation_loss
from banknlp.distillation.trainer import CachedTeacherLogits


def test_kd_loss_is_finite_and_lower_for_matching_logits() -> None:
    teacher = torch.tensor([[3.0, 1.0, -1.0], [0.0, 2.0, 1.0]])
    labels = torch.tensor([0, 1])
    matching, _ = distillation_loss(teacher.clone(), teacher, labels, alpha_ce=0.0, temperature=2.0)
    mismatched, _ = distillation_loss(-teacher, teacher, labels, alpha_ce=0.0, temperature=2.0)

    assert torch.isfinite(matching)
    assert matching < mismatched


def test_temperature_squared_is_applied_exactly_once() -> None:
    student = torch.tensor([[1.0, 0.0], [0.2, 0.8]])
    teacher = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
    labels = torch.tensor([0, 1])
    temperature = 3.0
    loss, components = distillation_loss(
        student, teacher, labels, alpha_ce=0.0, temperature=temperature
    )
    expected = (
        functional.kl_div(
            functional.log_softmax(student / temperature, dim=-1),
            functional.softmax(teacher / temperature, dim=-1),
            reduction="batchmean",
        )
        * temperature**2
    )

    assert torch.allclose(loss, expected)
    assert torch.allclose(components["kd_loss"], expected)


def test_cached_teacher_logits_align_a_minibatch_and_validate_labels() -> None:
    cache = CachedTeacherLogits(
        example_ids=np.asarray(["a", "b", "c"]),
        logits=np.asarray([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]]),
        labels=np.asarray([0, 1, 0]),
    )

    selected = cache.aligned(["c", "a"], np.asarray([0, 0]))

    assert selected.tolist() == [[2.0, -1.0], [1.0, 0.0]]
