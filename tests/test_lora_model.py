from __future__ import annotations

import pytest

pytest.importorskip("peft")

from transformers import DistilBertConfig, DistilBertForSequenceClassification

from banknlp.models.lora_classifier import LoraClassifierConfig, apply_lora


def test_lora_has_adapter_parameters_and_frozen_backbone() -> None:
    base = DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=128,
            max_position_embeddings=32,
            n_layers=1,
            n_heads=2,
            dim=16,
            hidden_dim=32,
            num_labels=3,
        )
    )
    model, metadata = apply_lora(base, LoraClassifierConfig())

    assert metadata["adapter_trainable_parameters"] > 0
    assert any(
        "lora_" in name and parameter.requires_grad for name, parameter in model.named_parameters()
    )
    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if "lora_" not in name and "classifier" not in name and "pre_classifier" not in name
    )
