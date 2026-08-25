from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pandas as pd

from banknlp.data.preprocess import normalize_text


def stable_example_id(split: str, original_index: int, text: str, label: int | str) -> str:
    """Build a deterministic identifier without depending on dataframe row order."""
    payload = "\x1f".join([str(split), str(int(original_index)), normalize_text(text), str(label)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def attach_stable_ids(
    frame: pd.DataFrame,
    *,
    split: str | None = None,
    original_index_column: str = "original_index",
) -> pd.DataFrame:
    """Return a copy with stable ``original_index`` and ``example_id`` columns."""
    result = frame.copy()
    if original_index_column not in result.columns:
        result[original_index_column] = result.index.astype(int)
    if split is not None:
        result["split"] = split
    required = {"text", "label_id", "split", original_index_column}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"Cannot build stable IDs; missing columns: {missing}")
    result["example_id"] = [
        stable_example_id(row.split, row.original_index, row.text, row.label_id)
        for row in result[["split", original_index_column, "text", "label_id"]]
        .rename(columns={original_index_column: "original_index"})
        .itertuples(index=False)
    ]
    ensure_unique_example_ids(result["example_id"].tolist())
    return result


def ensure_unique_example_ids(example_ids: Sequence[str]) -> None:
    ids = [str(item) for item in example_ids]
    if len(ids) != len(set(ids)):
        duplicates = pd.Series(ids)[pd.Series(ids).duplicated()].unique().tolist()
        raise ValueError(f"Duplicate example_id values: {duplicates[:5]}")


def align_by_example_id(
    expected_ids: Sequence[str],
    actual_ids: Sequence[str],
    values: np.ndarray,
    *,
    allow_extra: bool = False,
) -> np.ndarray:
    """Reorder values to expected IDs, optionally selecting a subset of actual rows."""
    expected = [str(item) for item in expected_ids]
    actual = [str(item) for item in actual_ids]
    ensure_unique_example_ids(expected)
    ensure_unique_example_ids(actual)
    array = np.asarray(values)
    if len(actual) != len(array):
        raise ValueError("actual_ids and values must have the same length")
    expected_set = set(expected)
    actual_set = set(actual)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing or (extra and not allow_extra):
        raise ValueError(f"example_id mismatch: missing={missing[:5]}, extra={extra[:5]}")
    positions = {example_id: idx for idx, example_id in enumerate(actual)}
    return array[[positions[example_id] for example_id in expected]]
