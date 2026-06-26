from __future__ import annotations

import pandas as pd

from banknlp.data.splits import stratified_train_validation_split


def test_stratified_split_expands_small_validation_set() -> None:
    frame = pd.DataFrame(
        {
            "text": [f"text {idx}" for idx in range(500)],
            "label_id": [idx % 77 for idx in range(500)],
            "label_name": [f"label_{idx % 77}" for idx in range(500)],
            "split": ["train"] * 500,
        }
    )
    train_df, val_df = stratified_train_validation_split(frame, validation_size=0.1, seed=42)

    assert len(train_df) + len(val_df) == len(frame)
    assert len(val_df) >= 77
    assert train_df["label_id"].nunique() == 77
