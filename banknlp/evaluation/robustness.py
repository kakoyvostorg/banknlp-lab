from __future__ import annotations

import hashlib
import re
import string
from collections.abc import Callable

import numpy as np
import pandas as pd

from banknlp.calibration.metrics import calibration_metrics, probabilities_from_logits
from banknlp.data.ids import align_by_example_id
from banknlp.data.preprocess import normalize_text

PROTECTED_WORDS = {
    "not",
    "no",
    "never",
    "card",
    "cash",
    "bank",
    "account",
    "transfer",
    "payment",
    "debit",
    "credit",
    "pin",
    "atm",
    "refund",
}


def remove_punctuation(text: str, _: int) -> str:
    table = str.maketrans("", "", string.punctuation)
    return normalize_text(text.translate(table))


def add_extra_spaces(text: str, seed: int) -> str:
    words = normalize_text(text).split()
    if len(words) < 2:
        return normalize_text(text) + " "
    position = seed % (len(words) - 1)
    return " ".join(words[: position + 1]) + "   " + " ".join(words[position + 1 :])


def safe_typo(text: str, seed: int) -> str:
    matches = [
        match
        for match in re.finditer(r"[A-Za-z]{5,}", text)
        if match.group(0).lower() not in PROTECTED_WORDS
    ]
    if not matches:
        return normalize_text(text)
    match = matches[seed % len(matches)]
    word = match.group(0)
    position = 1 + (seed % max(len(word) - 2, 1))
    if len(word) >= 6 and seed % 2 == 0:
        changed = word[:position] + word[position + 1] + word[position] + word[position + 2 :]
    else:
        changed = word[:position] + word[position + 1 :]
    return text[: match.start()] + changed + text[match.end() :]


def add_conversational_frame(text: str, seed: int) -> str:
    frames = ("please help,", "hi, could you help with this:", "I need some help:")
    return f"{frames[seed % len(frames)]} {normalize_text(text)}"


TRANSFORMS: dict[str, Callable[[str, int], str]] = {
    "remove_punctuation": remove_punctuation,
    "extra_spaces": add_extra_spaces,
    "safe_typo": safe_typo,
    "conversational_frame": add_conversational_frame,
}


def build_robustness_suite(frame: pd.DataFrame, *, seed: int = 42) -> pd.DataFrame:
    required = {"example_id", "text", "label_id"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Robustness input is missing columns: {missing}")
    rows: list[dict] = []
    for row in frame.itertuples(index=False):
        source = row._asdict()
        parent_id = str(source["example_id"])
        for transform_name, transform in TRANSFORMS.items():
            digest = hashlib.sha256(f"{seed}:{parent_id}:{transform_name}".encode()).digest()
            transform_seed = int.from_bytes(digest[:8], "big")
            transformed = transform(str(source["text"]), transform_seed)
            rows.append(
                {
                    **source,
                    "parent_example_id": parent_id,
                    "example_id": hashlib.sha256(
                        f"{parent_id}:{transform_name}:{transformed}".encode()
                    ).hexdigest(),
                    "text": transformed,
                    "transformation": transform_name,
                }
            )
    return pd.DataFrame(rows)


def evaluate_robustness_logits(
    clean_example_ids: np.ndarray,
    clean_logits: np.ndarray,
    transformed_frame: pd.DataFrame,
    transformed_example_ids: np.ndarray,
    transformed_logits: np.ndarray,
    *,
    temperature: float,
    confidence_threshold: float,
) -> dict[str, dict[str, float | int]]:
    """Compare each perturbation with its exact clean parent using frozen calibration."""
    required = {"example_id", "parent_example_id", "label_id", "transformation"}
    missing = sorted(required - set(transformed_frame.columns))
    if missing:
        raise ValueError(f"Transformed frame is missing columns: {missing}")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    frame = transformed_frame.reset_index(drop=True).copy()
    frame["example_id"] = frame["example_id"].astype(str)
    transformed_aligned = align_by_example_id(
        frame["example_id"].tolist(), transformed_example_ids.astype(str), transformed_logits
    )
    rows: dict[str, dict[str, float | int]] = {}
    for transformation, indices in frame.groupby("transformation").groups.items():
        positions = np.asarray(list(indices), dtype=int)
        subset = frame.iloc[positions]
        labels = subset["label_id"].to_numpy(dtype=int)
        clean_aligned = align_by_example_id(
            subset["parent_example_id"].astype(str).tolist(),
            clean_example_ids.astype(str),
            clean_logits,
        )
        clean_probabilities = probabilities_from_logits(clean_aligned / temperature)
        perturbed_probabilities = probabilities_from_logits(
            transformed_aligned[positions] / temperature
        )
        clean_predictions = clean_probabilities.argmax(axis=1)
        perturbed_predictions = perturbed_probabilities.argmax(axis=1)
        clean_accuracy = float((clean_predictions == labels).mean())
        perturbed_accuracy = float((perturbed_predictions == labels).mean())
        errors = perturbed_predictions != labels
        abstained = perturbed_probabilities.max(axis=1) < confidence_threshold
        rows[str(transformation)] = {
            "examples": int(len(labels)),
            "clean_accuracy": clean_accuracy,
            "perturbed_accuracy": perturbed_accuracy,
            "absolute_degradation": clean_accuracy - perturbed_accuracy,
            "clean_mean_confidence": float(clean_probabilities.max(axis=1).mean()),
            "perturbed_mean_confidence": float(perturbed_probabilities.max(axis=1).mean()),
            "confidence_change": float(
                perturbed_probabilities.max(axis=1).mean() - clean_probabilities.max(axis=1).mean()
            ),
            "clean_ece": float(calibration_metrics(clean_probabilities, labels)["ece"]),
            "perturbed_ece": float(calibration_metrics(perturbed_probabilities, labels)["ece"]),
            "error_count": int(errors.sum()),
            "abstention_capture_rate": float((abstained & errors).sum() / errors.sum())
            if errors.any()
            else 0.0,
        }
    return rows
