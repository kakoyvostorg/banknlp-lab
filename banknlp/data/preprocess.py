from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

REQUIRED_COLUMNS = ("text", "label_id", "label_name", "split")


def normalize_text(text: str) -> str:
    """Normalize whitespace while preserving casing and banking entities."""
    return re.sub(r"\s+", " ", str(text)).strip()


def preprocess_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    if "text" not in frame.columns:
        raise ValueError("Input frame must contain a 'text' column.")
    frame["text"] = frame["text"].map(normalize_text)
    return frame


def validate_columns(df: pd.DataFrame, required: Iterable[str] = REQUIRED_COLUMNS) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def build_label_mapping(label_names: list[str]) -> dict[str, dict[str, str] | dict[str, int]]:
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    id_to_label = {str(idx): label for idx, label in enumerate(label_names)}
    return {"label_to_id": label_to_id, "id_to_label": id_to_label}


def labels_from_mapping(mapping: dict) -> list[str]:
    id_to_label = mapping["id_to_label"]
    return [id_to_label[str(idx)] for idx in range(len(id_to_label))]
