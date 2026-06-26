from __future__ import annotations

import math

import numpy as np
import pandas as pd


def stratified_train_validation_split(
    df: pd.DataFrame,
    validation_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if validation_size <= 0:
        return df.reset_index(drop=True), df.iloc[0:0].copy()
    label_counts = df["label_id"].value_counts()
    n_classes = int(label_counts.size)
    if label_counts.min() < 2:
        return random_train_validation_split(df, validation_size, seed)

    requested_val_count = math.ceil(len(df) * validation_size)
    val_count = max(requested_val_count, n_classes)
    val_count = min(val_count, len(df) - n_classes)
    val_indices = _stratified_sample_indices(df, sample_size=val_count, seed=seed)
    val_df = df.loc[val_indices]
    train_df = df.drop(index=val_indices)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def random_train_validation_split(
    df: pd.DataFrame,
    validation_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_count = math.ceil(len(df) * validation_size)
    val_count = min(max(val_count, 1), len(df) - 1)
    shuffled = df.sample(frac=1.0, random_state=seed)
    val_df = shuffled.iloc[:val_count]
    train_df = shuffled.iloc[val_count:]
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def stratified_sample_frame(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    if "label_id" not in df.columns:
        return df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    n_classes = int(df["label_id"].nunique())
    if sample_size < n_classes:
        raise ValueError(f"sample_size must be at least the number of classes ({n_classes}).")
    indices = _stratified_sample_indices(df, sample_size=sample_size, seed=seed)
    return df.loc[indices].sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _stratified_sample_indices(df: pd.DataFrame, sample_size: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    groups = [(label_id, group.index.to_numpy()) for label_id, group in df.groupby("label_id")]
    total = len(df)
    allocations = []
    for label_id, indices in groups:
        exact = len(indices) * sample_size / total
        base = int(math.floor(exact))
        if sample_size >= len(groups):
            base = max(1, base)
        base = min(base, len(indices))
        allocations.append(
            {
                "label_id": label_id,
                "indices": indices,
                "count": base,
                "remainder": exact - math.floor(exact),
            }
        )

    allocated = sum(item["count"] for item in allocations)
    remaining = sample_size - allocated

    if remaining > 0:
        candidates = sorted(allocations, key=lambda item: item["remainder"], reverse=True)
        while remaining > 0:
            changed = False
            for item in candidates:
                if item["count"] < len(item["indices"]):
                    item["count"] += 1
                    remaining -= 1
                    changed = True
                    if remaining == 0:
                        break
            if not changed:
                break
    elif remaining < 0:
        candidates = sorted(allocations, key=lambda item: item["remainder"])
        while remaining < 0:
            changed = False
            for item in candidates:
                minimum = 1 if sample_size >= len(groups) else 0
                if item["count"] > minimum:
                    item["count"] -= 1
                    remaining += 1
                    changed = True
                    if remaining == 0:
                        break
            if not changed:
                break

    selected: list[int] = []
    for item in allocations:
        chosen = rng.choice(item["indices"], size=item["count"], replace=False)
        selected.extend(int(index) for index in chosen)
    rng.shuffle(selected)
    return selected
