from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import AutoModelForSequenceClassification

from banknlp.config import read_json
from banknlp.data.preprocess import labels_from_mapping


def load_sequence_classifier(checkpoint: str | Path) -> Any:
    """Load full or PEFT classifiers with the saved task label cardinality."""
    checkpoint = Path(checkpoint)
    if not (checkpoint / "adapter_config.json").exists():
        return AutoModelForSequenceClassification.from_pretrained(checkpoint)

    labels_path = checkpoint.parent / "labels.json"
    if not labels_path.is_file():
        raise FileNotFoundError(f"PEFT checkpoint is missing sibling labels.json: {checkpoint}")
    labels = labels_from_mapping(read_json(labels_path))
    try:
        from peft import AutoPeftModelForSequenceClassification
    except ImportError as exc:
        raise RuntimeError("PEFT checkpoint loading requires peft") from exc
    return AutoPeftModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=len(labels),
        id2label={index: label for index, label in enumerate(labels)},
        label2id={label: index for index, label in enumerate(labels)},
    )
