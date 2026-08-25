from __future__ import annotations

import torch
import torch.nn.functional as functional


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_labels: torch.Tensor,
    *,
    alpha_ce: float = 0.5,
    temperature: float = 2.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combine hard-label CE with teacher-to-student logit distillation."""
    if not 0.0 <= alpha_ce <= 1.0:
        raise ValueError("alpha_ce must be in [0, 1]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("teacher and student logits must have identical shape")
    ce_loss = functional.cross_entropy(student_logits, hard_labels)
    soft_targets = functional.softmax(teacher_logits.detach() / temperature, dim=-1)
    student_log_probs = functional.log_softmax(student_logits / temperature, dim=-1)
    kd_loss_unscaled = functional.kl_div(student_log_probs, soft_targets, reduction="batchmean")
    kd_loss = kd_loss_unscaled * temperature**2
    loss = alpha_ce * ce_loss + (1.0 - alpha_ce) * kd_loss
    return loss, {"ce_loss": ce_loss, "kd_loss": kd_loss}
