from __future__ import annotations

from typing import Any

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_student_components(
    model_name_or_path: str,
    labels: list[str],
    revision: str | None = None,
) -> tuple[Any, AutoModelForSequenceClassification]:
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for idx, label in enumerate(labels)}
    revision_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **revision_kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=False,
        **revision_kwargs,
    )
    return tokenizer, model
