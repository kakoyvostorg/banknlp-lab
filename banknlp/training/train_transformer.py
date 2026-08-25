from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from banknlp.config import ensure_dir, load_yaml, read_json, write_json
from banknlp.data.load import load_processed_data
from banknlp.data.preprocess import labels_from_mapping
from banknlp.data.splits import stratified_sample_frame, stratified_train_validation_split
from banknlp.metrics.classification import build_error_analysis, compute_classification_metrics
from banknlp.models.transformer_classifier import (
    BankingIntentDataset,
    TransformerModelConfig,
    load_transformer_components,
)
from banknlp.utils import resolve_device, set_seed


@dataclass(frozen=True)
class TransformerTrainingConfig:
    device: str = "auto"
    epochs: int = 3
    train_batch_size: int = 8
    eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 2
    num_workers: int = 0

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> TransformerTrainingConfig:
        return cls(
            device=str(payload.get("device", cls.device)),
            epochs=int(payload.get("epochs", cls.epochs)),
            train_batch_size=int(payload.get("train_batch_size", cls.train_batch_size)),
            eval_batch_size=int(payload.get("eval_batch_size", cls.eval_batch_size)),
            gradient_accumulation_steps=int(
                payload.get("gradient_accumulation_steps", cls.gradient_accumulation_steps)
            ),
            learning_rate=float(payload.get("learning_rate", cls.learning_rate)),
            weight_decay=float(payload.get("weight_decay", cls.weight_decay)),
            warmup_ratio=float(payload.get("warmup_ratio", cls.warmup_ratio)),
            max_grad_norm=float(payload.get("max_grad_norm", cls.max_grad_norm)),
            early_stopping_patience=int(
                payload.get("early_stopping_patience", cls.early_stopping_patience)
            ),
            num_workers=int(payload.get("num_workers", cls.num_workers)),
        )


def train_transformer_from_config(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    seed = int(config.get("seed", 42))
    split_seed = int(config.get("data", {}).get("split_seed", seed))
    set_seed(seed)

    labels = labels_from_mapping(read_json(config["data"]["labels_path"]))
    train_full_df, test_df = load_processed_data(
        config["data"]["train_path"],
        config["data"]["test_path"],
    )
    train_full_df = _maybe_limit_frame(
        train_full_df,
        config.get("data", {}).get("limit_train_samples"),
        split_seed,
    )
    test_df = _maybe_limit_frame(
        test_df,
        config.get("data", {}).get("limit_eval_samples"),
        seed,
    )

    train_df, val_df = stratified_train_validation_split(
        train_full_df,
        validation_size=float(config.get("data", {}).get("validation_size", 0.1)),
        seed=split_seed,
    )
    if val_df.empty:
        raise ValueError("Validation split is empty; official test cannot be used as fallback.")

    model_config = TransformerModelConfig.from_mapping(config.get("model", {}))
    training_config = TransformerTrainingConfig.from_mapping(config.get("training", {}))
    device = resolve_device(training_config.device)

    tokenizer, model = load_transformer_components(
        model_config.pretrained_model_name,
        labels,
        model_config.pretrained_model_revision,
    )
    model.to(device)

    train_loader = _build_loader(
        train_df,
        tokenizer,
        model_config.max_length,
        training_config.train_batch_size,
        shuffle=True,
        num_workers=training_config.num_workers,
    )
    val_loader = _build_loader(
        val_df,
        tokenizer,
        model_config.max_length,
        training_config.eval_batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
    )
    test_loader = _build_loader(
        test_df,
        tokenizer,
        model_config.max_length,
        training_config.eval_batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    update_steps_per_epoch = max(
        1,
        int(np.ceil(len(train_loader) / training_config.gradient_accumulation_steps)),
    )
    total_training_steps = update_steps_per_epoch * training_config.epochs
    warmup_steps = int(total_training_steps * training_config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    artifact_dir = ensure_dir(config["output"]["artifact_dir"])
    checkpoint_dir = ensure_dir(artifact_dir / "checkpoint")
    training_rows: list[dict[str, Any]] = []
    best_macro_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, training_config.epochs + 1):
        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            training_config,
            epoch,
        )
        val_outputs = evaluate_transformer(model, val_loader, device)
        val_metrics = compute_classification_metrics(
            y_true=val_outputs["labels"],
            y_pred=val_outputs["predictions"],
            labels=labels,
            probabilities=val_outputs["probabilities"],
            top_k=int(config.get("evaluation", {}).get("top_k", 3)),
            confidence_threshold=float(
                config.get("evaluation", {}).get("confidence_threshold", 0.6)
            ),
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_critical_recall": val_metrics["business"]["critical_recall"],
        }
        training_rows.append(row)

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = float(val_metrics["macro_f1"])
            epochs_without_improvement = 0
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            write_json(checkpoint_dir / "labels.json", read_json(config["data"]["labels_path"]))
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= training_config.early_stopping_patience:
            break

    pd.DataFrame(training_rows).to_csv(artifact_dir / "training_log.csv", index=False)

    tokenizer, model = load_transformer_components(str(checkpoint_dir), labels)
    model.to(device)
    test_outputs = evaluate_transformer(model, test_loader, device)
    metrics = compute_classification_metrics(
        y_true=test_outputs["labels"],
        y_pred=test_outputs["predictions"],
        labels=labels,
        probabilities=test_outputs["probabilities"],
        top_k=int(config.get("evaluation", {}).get("top_k", 3)),
        confidence_threshold=float(config.get("evaluation", {}).get("confidence_threshold", 0.6)),
    )
    write_json(artifact_dir / "metrics.json", metrics)

    error_analysis = build_error_analysis(
        texts=test_df["text"],
        y_true=test_outputs["labels"],
        y_pred=test_outputs["predictions"],
        labels=labels,
        probabilities=test_outputs["probabilities"],
    )
    error_analysis.to_csv(artifact_dir / "error_analysis.csv", index=False)

    return {
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "device": str(device),
        "best_val_macro_f1": best_macro_f1,
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_critical_recall": metrics["business"]["critical_recall"],
    }


def evaluate_transformer(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    all_probabilities: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in data_loader:
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            probabilities = torch.softmax(outputs.logits, dim=-1)
            all_probabilities.append(probabilities.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    probabilities_array = np.concatenate(all_probabilities, axis=0)
    labels_array = np.concatenate(all_labels, axis=0)
    return {
        "labels": labels_array,
        "probabilities": probabilities_array,
        "predictions": probabilities_array.argmax(axis=1),
    }


def _train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    training_config: TransformerTrainingConfig,
    epoch: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    progress = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)

    for step, batch in enumerate(progress, start=1):
        labels = batch.pop("labels").to(device)
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch, labels=labels)
        loss = outputs.loss / training_config.gradient_accumulation_steps
        loss.backward()
        losses.append(float(loss.detach().cpu()) * training_config.gradient_accumulation_steps)

        should_step = step % training_config.gradient_accumulation_steps == 0 or step == len(
            train_loader
        )
        if should_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        progress.set_postfix(loss=np.mean(losses[-20:]))

    return float(np.mean(losses)) if losses else 0.0


def _build_loader(
    frame: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = BankingIntentDataset(frame, tokenizer, max_length=max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )


def _maybe_limit_frame(df: pd.DataFrame, limit: Any, seed: int) -> pd.DataFrame:
    if limit is None:
        return df
    limit_int = int(limit)
    if limit_int <= 0 or limit_int >= len(df):
        return df
    if "label_id" not in df.columns:
        return df.sample(n=limit_int, random_state=seed).reset_index(drop=True)
    n_classes = int(df["label_id"].nunique())
    if limit_int < n_classes * 2:
        raise ValueError(
            f"limit_train_samples/limit_eval_samples must be at least {n_classes * 2} "
            "for stratified sampling on BANKING77."
        )
    return stratified_sample_frame(df, sample_size=limit_int, seed=seed)
