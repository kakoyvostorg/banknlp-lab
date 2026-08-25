from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banknlp.evaluation.efficiency import parameter_counts


@dataclass(frozen=True)
class LoraClassifierConfig:
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    bias: str = "none"
    target_modules: tuple[str, ...] = ("q_lin", "v_lin")
    modules_to_save: tuple[str, ...] = ("pre_classifier", "classifier")

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> LoraClassifierConfig:
        return cls(
            r=int(payload.get("r", cls.r)),
            lora_alpha=int(payload.get("lora_alpha", cls.lora_alpha)),
            lora_dropout=float(payload.get("lora_dropout", cls.lora_dropout)),
            bias=str(payload.get("bias", cls.bias)),
            target_modules=tuple(payload.get("target_modules", cls.target_modules)),
            modules_to_save=tuple(payload.get("modules_to_save", cls.modules_to_save)),
        )


def find_target_modules(
    model: torch.nn.Module, target_modules: tuple[str, ...]
) -> dict[str, list[str]]:
    names = [name for name, _ in model.named_modules()]
    found = {
        target: [name for name in names if name == target or name.endswith(f".{target}")]
        for target in target_modules
    }
    missing = [target for target, matches in found.items() if not matches]
    if missing:
        raise ValueError(f"LoRA target modules not found: {missing}")
    return found


def load_lora_components(
    model_name_or_path: str,
    labels: list[str],
    config: LoraClassifierConfig,
    revision: str | None = None,
) -> tuple[Any, torch.nn.Module, dict[str, Any]]:
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for idx, label in enumerate(labels)}
    revision_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **revision_kwargs)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        **revision_kwargs,
    )
    model, metadata = apply_lora(base_model, config, revision=revision)
    metadata["base_model"] = model_name_or_path
    metadata["base_model_revision"] = revision
    return tokenizer, model, metadata


def apply_lora(
    base_model: torch.nn.Module,
    config: LoraClassifierConfig,
    *,
    revision: str | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Inject and validate LoRA on an already constructed classifier."""
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:  # pragma: no cover - dependency error is environment-specific.
        raise RuntimeError("LoRA experiments require the 'peft' package") from exc

    matched_modules = find_target_modules(base_model, config.target_modules)
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias=config.bias,
        target_modules=list(config.target_modules),
        modules_to_save=list(config.modules_to_save),
        revision=revision,
    )
    model = get_peft_model(base_model, peft_config)
    counts = parameter_counts(model)
    adapter_trainable = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" in name
    )
    if adapter_trainable == 0:
        raise RuntimeError("LoRA injection produced zero trainable adapter parameters")
    trainable_backbone = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and "lora_" not in name
        and not any(module in name for module in config.modules_to_save)
    ]
    if trainable_backbone:
        raise RuntimeError(f"Unexpected trainable backbone parameters: {trainable_backbone[:5]}")
    metadata: dict[str, Any] = {
        **counts,
        "adapter_trainable_parameters": int(adapter_trainable),
        "matched_target_modules": matched_modules,
    }
    return model, metadata
