from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase


@dataclass(frozen=True)
class TransformerModelConfig:
    pretrained_model_name: str = "distilbert-base-uncased"
    pretrained_model_revision: str | None = None
    max_length: int = 96

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> TransformerModelConfig:
        return cls(
            pretrained_model_name=str(
                payload.get("pretrained_model_name", cls.pretrained_model_name)
            ),
            pretrained_model_revision=(
                str(payload["pretrained_model_revision"])
                if payload.get("pretrained_model_revision")
                else None
            ),
            max_length=int(payload.get("max_length", cls.max_length)),
        )


class BankingIntentDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        self.texts = frame["text"].astype(str).tolist()
        self.labels = frame["label_id"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def load_transformer_components(
    model_name_or_path: str,
    labels: list[str],
    revision: str | None = None,
) -> tuple[PreTrainedTokenizerBase, AutoModelForSequenceClassification]:
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for idx, label in enumerate(labels)}
    revision_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **revision_kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        **revision_kwargs,
    )
    return tokenizer, model
