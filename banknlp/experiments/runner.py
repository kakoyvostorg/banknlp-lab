from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import math
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from banknlp.config import ensure_dir, load_yaml, read_json, write_json
from banknlp.data.ids import attach_stable_ids
from banknlp.data.load import BANKING77_LABELS
from banknlp.data.preprocess import (
    build_label_mapping,
    labels_from_mapping,
    preprocess_frame,
    validate_columns,
)
from banknlp.data.splits import stratified_sample_frame, stratified_train_validation_split
from banknlp.distillation.trainer import CachedTeacherLogits, compute_cached_distillation_loss
from banknlp.evaluation.efficiency import parameter_counts
from banknlp.experiments.protocol import protocol_hash
from banknlp.experiments.registry import (
    ExperimentRegistry,
    resolved_dataset_revision,
    source_tree_sha256,
)
from banknlp.metrics.classification import compute_classification_metrics
from banknlp.models.lora_classifier import LoraClassifierConfig, load_lora_components
from banknlp.models.student_classifier import load_student_components
from banknlp.models.transformer_classifier import load_transformer_components
from banknlp.training.train_transformer import TransformerTrainingConfig
from banknlp.utils import resolve_device, set_seed


class ReliabilityDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer: Any, max_length: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        encoded = self.tokenizer(
            str(row["text"]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(int(row["label_id"]), dtype=torch.long)
        item["example_id"] = str(row["example_id"])
        return item


def run_experiment(
    config_path: str | Path,
    *,
    smoke: bool = False,
    allow_test: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Run one reliability experiment with validation-only model selection."""
    config = load_yaml(config_path)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    experiment_type = str(config.get("experiment", {}).get("type", "student"))
    if experiment_type == "baseline":
        from banknlp.experiments.baseline_runner import run_baseline_experiment

        return run_baseline_experiment(config, smoke=smoke, allow_test=allow_test, resume=resume)
    if experiment_type not in {"teacher", "lora", "student", "student_kd"}:
        raise ValueError(f"Unsupported experiment type: {experiment_type}")

    test_requested = bool(config.get("evaluation", {}).get("evaluate_test", False))
    labels, train_df, val_df, test_df = _prepare_data(
        config,
        seed=seed,
        smoke=smoke,
        load_test=test_requested and allow_test,
    )
    training_mapping = dict(config.get("training", {}))
    if smoke:
        training_mapping.update(
            {
                "device": "cpu",
                "epochs": 1,
                "train_batch_size": 256,
                "eval_batch_size": 256,
                "gradient_accumulation_steps": 1,
                "early_stopping_patience": 1,
                "num_workers": 0,
            }
        )
    training_config = TransformerTrainingConfig.from_mapping(training_mapping)
    device = torch.device("cpu") if smoke else resolve_device(training_config.device)
    tracking_config = copy.deepcopy(config)
    protocol_metadata = _load_protocol_metadata(config)
    source_revision = source_tree_sha256()
    tracking_config["_runtime"] = {
        "smoke": smoke,
        "test_enabled": allow_test,
        "protocol_sha256": protocol_metadata.get("sha256", ""),
        "source_tree_sha256": source_revision,
    }
    registry = ExperimentRegistry(
        Path(config.get("tracking", {}).get("artifact_root", "artifacts"))
    )
    row, skipped = registry.start(
        tracking_config,
        model_name=str(config.get("experiment", {}).get("name", experiment_type)),
        seed=seed,
        dataset_revision=resolved_dataset_revision(config),
        device=str(device),
        precision=str(config.get("training", {}).get("precision", "float32")),
        model_revision=str(config.get("model", {}).get("pretrained_model_revision", "")),
        protocol_sha256=str(protocol_metadata.get("sha256", "")),
        source_tree_revision=source_revision,
        resume=resume,
    )
    if skipped:
        return {
            "run_id": row["run_id"],
            "status": "completed",
            "skipped": True,
            "artifact_dir": row["artifact_dir"],
        }

    run_id = row["run_id"]
    artifact_dir = Path(row["artifact_dir"])
    try:
        if protocol_metadata:
            shutil.copyfile(protocol_metadata["path"], artifact_dir / "protocol.yaml")
        registry.annotate_manifest(
            run_id,
            protocol=protocol_metadata,
            source={
                "git_commit": row["git_commit"],
                "source_tree_sha256": source_revision,
            },
            environment=_environment_metadata(),
            data=_data_provenance(config, include_test=test_requested and allow_test),
        )
        tokenizer, model, model_metadata = _build_model(
            experiment_type, config, labels, smoke=smoke, seed=seed
        )
        model.to(device)
        counts = parameter_counts(model)
        model_metadata = {
            **model_metadata,
            **counts,
            "smoke_backend": smoke,
            "exclude_from_research_results": bool(
                smoke or config.get("experiment", {}).get("smoke_only", False)
            ),
        }
        write_json(artifact_dir / "model_metadata.json", model_metadata)
        write_json(artifact_dir / "labels.json", build_label_mapping(labels))

        max_length = int(config.get("model", {}).get("max_length", 96))
        train_loader = _build_loader(
            train_df,
            tokenizer,
            max_length,
            training_config.train_batch_size,
            shuffle=True,
            num_workers=training_config.num_workers,
        )
        val_loader = _build_loader(
            val_df,
            tokenizer,
            max_length,
            training_config.eval_batch_size,
            shuffle=False,
            num_workers=training_config.num_workers,
        )
        test_loader = (
            _build_loader(
                test_df,
                tokenizer,
                max_length,
                training_config.eval_batch_size,
                shuffle=False,
                num_workers=training_config.num_workers,
            )
            if test_df is not None
            else None
        )

        training_rows: list[dict[str, Any]] = []
        best_macro_f1 = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        reuse_accepted = False
        if model_metadata.get("reuse_candidate_loaded"):
            candidate_outputs = evaluate_logits(model, val_loader, device)
            candidate_probabilities = _softmax_numpy(candidate_outputs["logits"])
            candidate_metrics = compute_classification_metrics(
                candidate_outputs["labels"],
                candidate_probabilities.argmax(axis=1),
                labels,
                probabilities=candidate_probabilities,
                top_k=int(config.get("evaluation", {}).get("top_k", 3)),
                confidence_threshold=float(
                    config.get("evaluation", {}).get("confidence_threshold", 0.6)
                ),
            )
            minimum_reuse_f1 = float(config.get("model", {}).get("reuse_min_val_macro_f1", 0.0))
            reuse_accepted = candidate_metrics["macro_f1"] >= minimum_reuse_f1
            model_metadata.update(
                {
                    "reuse_validation_macro_f1": candidate_metrics["macro_f1"],
                    "reuse_min_val_macro_f1": minimum_reuse_f1,
                    "reuse_accepted": reuse_accepted,
                }
            )
            if reuse_accepted:
                best_macro_f1 = float(candidate_metrics["macro_f1"])
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                training_rows.append(
                    {
                        "epoch": 0,
                        "train_loss": 0.0,
                        "train_ce_loss": 0.0,
                        "train_kd_loss": 0.0,
                        "val_accuracy": candidate_metrics["accuracy"],
                        "val_macro_f1": candidate_metrics["macro_f1"],
                        "val_critical_recall": candidate_metrics["business"]["critical_recall"],
                        "checkpoint_reused": True,
                    }
                )
            else:
                base_name = str(config["model"]["pretrained_model_name"])
                base_revision = config["model"].get("pretrained_model_revision")
                _, model = load_transformer_components(base_name, labels, base_revision)
                model.to(device)
                model_metadata.update(parameter_counts(model))
                model_metadata["retrained_from_base"] = True
        write_json(artifact_dir / "model_metadata.json", model_metadata)

        teacher_cache = _load_teacher_cache(
            experiment_type,
            config,
            train_df,
            labels,
            artifact_dir,
            smoke=smoke,
            seed=seed,
        )
        optimizer = AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        total_steps = max(
            1,
            math.ceil(len(train_loader) / training_config.gradient_accumulation_steps)
            * training_config.epochs,
        )
        scheduler = _linear_warmup_decay_scheduler(
            optimizer, total_steps=total_steps, warmup_ratio=training_config.warmup_ratio
        )
        stale_epochs = 0
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        epochs = () if reuse_accepted else range(1, training_config.epochs + 1)
        for epoch in epochs:
            train_metrics = _train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                training_config,
                teacher_cache=teacher_cache,
                distillation_config=config.get("distillation", {}),
            )
            val_outputs = evaluate_logits(model, val_loader, device)
            val_probabilities = _softmax_numpy(val_outputs["logits"])
            val_metrics = compute_classification_metrics(
                val_outputs["labels"],
                val_probabilities.argmax(axis=1),
                labels,
                probabilities=val_probabilities,
                top_k=int(config.get("evaluation", {}).get("top_k", 3)),
                confidence_threshold=float(
                    config.get("evaluation", {}).get("confidence_threshold", 0.6)
                ),
            )
            training_rows.append(
                {
                    "epoch": epoch,
                    **train_metrics,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_critical_recall": val_metrics["business"]["critical_recall"],
                }
            )
            if val_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = float(val_metrics["macro_f1"])
                stale_epochs = 0
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            else:
                stale_epochs += 1
            if stale_epochs >= training_config.early_stopping_patience:
                break

        if best_state is None:
            raise RuntimeError("Training completed without a validation checkpoint")
        model.load_state_dict(best_state)
        train_time_seconds = time.perf_counter() - started
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        pd.DataFrame(training_rows).to_csv(artifact_dir / "training_log.csv", index=False)
        checkpoint_dir = ensure_dir(artifact_dir / "checkpoint")
        _save_model(model, tokenizer, checkpoint_dir, smoke=smoke)

        val_outputs = evaluate_logits(model, val_loader, device)
        _save_logits(artifact_dir / "val_logits.npz", val_outputs)
        val_probabilities = _softmax_numpy(val_outputs["logits"])
        val_metrics = compute_classification_metrics(
            val_outputs["labels"],
            val_probabilities.argmax(axis=1),
            labels,
            probabilities=val_probabilities,
            top_k=int(config.get("evaluation", {}).get("top_k", 3)),
            confidence_threshold=float(
                config.get("evaluation", {}).get("confidence_threshold", 0.6)
            ),
        )
        metrics: dict[str, Any] = {
            "run_id": run_id,
            "status": "smoke" if smoke else "validation_complete",
            "selection_split": "validation",
            "best_val_macro_f1": best_macro_f1,
            "train_time_seconds": train_time_seconds,
            "peak_vram_mb": peak_vram_mb,
            "model": model_metadata,
            "validation": val_metrics,
        }

        if experiment_type == "teacher":
            train_eval_loader = _build_loader(
                train_df,
                tokenizer,
                max_length,
                training_config.eval_batch_size,
                shuffle=False,
                num_workers=training_config.num_workers,
            )
            _save_logits(
                artifact_dir / "train_logits.npz", evaluate_logits(model, train_eval_loader, device)
            )

        test_enabled = bool(config.get("evaluation", {}).get("evaluate_test", False))
        if test_enabled and not allow_test:
            metrics["test"] = {"status": "blocked", "reason": "--allow-test was not provided"}
        elif test_enabled and allow_test:
            if smoke or test_loader is None:
                raise ValueError("Smoke runs never evaluate official test data")
            registry.record_test_access(
                run_id, str(config.get("evaluation", {}).get("test_reason", "final evaluation"))
            )
            test_outputs = evaluate_logits(model, test_loader, device)
            _save_logits(artifact_dir / "test_logits.npz", test_outputs)
            test_probabilities = _softmax_numpy(test_outputs["logits"])
            metrics["test"] = compute_classification_metrics(
                test_outputs["labels"],
                test_probabilities.argmax(axis=1),
                labels,
                probabilities=test_probabilities,
                top_k=int(config.get("evaluation", {}).get("top_k", 3)),
                confidence_threshold=float(
                    config.get("evaluation", {}).get("confidence_threshold", 0.6)
                ),
            )

        write_json(artifact_dir / "metrics.json", metrics)
        registry.annotate_manifest(run_id, artifacts=_artifact_index(artifact_dir))
        registry.finish(run_id, status="completed")
        return {
            "run_id": run_id,
            "status": "completed",
            "skipped": False,
            "artifact_dir": str(artifact_dir),
            "smoke": smoke,
            "best_val_macro_f1": best_macro_f1,
        }
    except BaseException as exc:
        error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        (artifact_dir / "stderr.log").write_text(error_text, encoding="utf-8")
        registry.annotate_manifest(run_id, artifacts=_artifact_index(artifact_dir))
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, TimeoutError)) else "failed"
        registry.finish(run_id, status=status, error=str(exc))
        raise


def evaluate_logits(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, np.ndarray]:
    model.eval()
    logits_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    example_ids: list[str] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch_ids = [str(item) for item in batch.pop("example_id")]
            tensors = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**tensors)
            logits_rows.append(outputs.logits.detach().cpu().numpy())
            label_rows.append(labels.detach().cpu().numpy())
            example_ids.extend(batch_ids)
    return {
        "example_ids": np.asarray(example_ids, dtype="U64"),
        "logits": np.concatenate(logits_rows),
        "labels": np.concatenate(label_rows),
    }


def _prepare_data(
    config: dict[str, Any], *, seed: int, smoke: bool, load_test: bool
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    split_seed = int(config.get("data", {}).get("split_seed", seed))
    if smoke:
        labels = list(BANKING77_LABELS)
        rows = []
        original_index = 0
        for label_id, label in enumerate(labels):
            for variant in range(2):
                rows.append(
                    {
                        "text": f"synthetic local smoke example {variant} for {label}",
                        "label_id": label_id,
                        "label_name": label,
                        "split": "train",
                        "original_index": original_index,
                    }
                )
                original_index += 1
        full = attach_stable_ids(pd.DataFrame(rows), split="train")
        train_df, val_df = stratified_train_validation_split(
            full, validation_size=0.5, seed=split_seed
        )
        return labels, train_df, val_df, None

    data_config = config["data"]
    labels = labels_from_mapping(read_json(data_config["labels_path"]))
    full_train = preprocess_frame(pd.read_parquet(data_config["train_path"]))
    validate_columns(full_train)
    full_train = attach_stable_ids(full_train, split="train")
    test_df = None
    if load_test:
        test_df = preprocess_frame(pd.read_parquet(data_config["test_path"]))
        validate_columns(test_df)
        test_df = attach_stable_ids(test_df, split="test")
    full_train = _maybe_limit(
        full_train, data_config.get("limit_train_samples"), split_seed
    )
    train_df, val_df = stratified_train_validation_split(
        full_train,
        validation_size=float(data_config.get("validation_size", 0.1)),
        seed=split_seed,
    )
    if val_df.empty:
        raise ValueError("Validation split is empty; official test cannot be used as fallback")
    return labels, train_df, val_df, test_df


def _build_model(
    experiment_type: str,
    config: dict[str, Any],
    labels: list[str],
    *,
    smoke: bool,
    seed: int,
) -> tuple[Any, torch.nn.Module, dict[str, Any]]:
    if smoke:
        return (
            _SmokeTokenizer(),
            _SmokeClassifier(len(labels), seed=seed),
            {"model_name": "synthetic-smoke-classifier"},
        )
    model_name = str(config["model"]["pretrained_model_name"])
    model_revision = config.get("model", {}).get("pretrained_model_revision")
    if experiment_type == "lora":
        return load_lora_components(
            model_name,
            labels,
            LoraClassifierConfig.from_mapping(config.get("lora", {})),
            model_revision,
        )
    if experiment_type in {"student", "student_kd"}:
        tokenizer, model = load_student_components(model_name, labels, model_revision)
    else:
        reuse_checkpoint = config.get("model", {}).get("reuse_checkpoint")
        if experiment_type == "teacher" and reuse_checkpoint and Path(reuse_checkpoint).exists():
            try:
                tokenizer, model = load_transformer_components(str(reuse_checkpoint), labels)
                return (
                    tokenizer,
                    model,
                    {
                        "model_name": model_name,
                        "model_revision": model_revision,
                        "reuse_candidate": str(reuse_checkpoint),
                        "reuse_candidate_loaded": True,
                    },
                )
            except Exception as exc:
                tokenizer, model = load_transformer_components(
                    model_name, labels, model_revision
                )
                return (
                    tokenizer,
                    model,
                    {
                        "model_name": model_name,
                        "model_revision": model_revision,
                        "reuse_candidate": str(reuse_checkpoint),
                        "reuse_candidate_loaded": False,
                        "reuse_load_error": str(exc),
                        "retrained_from_base": True,
                    },
                )
        tokenizer, model = load_transformer_components(model_name, labels, model_revision)
    return tokenizer, model, {"model_name": model_name, "model_revision": model_revision}


def _train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    training_config: TransformerTrainingConfig,
    *,
    teacher_cache: CachedTeacherLogits | None,
    distillation_config: dict[str, Any],
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    ce_losses: list[float] = []
    kd_losses: list[float] = []
    for step, batch in enumerate(loader, start=1):
        labels = batch.pop("labels").to(device)
        example_ids = [str(item) for item in batch.pop("example_id")]
        tensors = {key: value.to(device) for key, value in batch.items()}
        logits = model(**tensors).logits
        if teacher_cache is None:
            loss = functional.cross_entropy(logits, labels)
            components = {"ce_loss": loss}
        else:
            teacher_logits = teacher_cache.aligned(example_ids, labels.detach().cpu().numpy())
            loss, components = compute_cached_distillation_loss(
                logits,
                torch.as_tensor(teacher_logits),
                labels,
                alpha_ce=float(distillation_config.get("alpha_ce", 0.5)),
                temperature=float(distillation_config.get("temperature", 2.0)),
            )
        scaled_loss = loss / training_config.gradient_accumulation_steps
        scaled_loss.backward()
        losses.append(float(loss.detach().cpu()))
        ce_losses.append(float(components["ce_loss"].detach().cpu()))
        if "kd_loss" in components:
            kd_losses.append(float(components["kd_loss"].detach().cpu()))
        should_step = step % training_config.gradient_accumulation_steps == 0 or step == len(loader)
        if should_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return {
        "train_loss": float(np.mean(losses)),
        "train_ce_loss": float(np.mean(ce_losses)),
        "train_kd_loss": float(np.mean(kd_losses)) if kd_losses else 0.0,
    }


def _load_teacher_cache(
    experiment_type: str,
    config: dict[str, Any],
    train_df: pd.DataFrame,
    labels: list[str],
    artifact_dir: Path,
    *,
    smoke: bool,
    seed: int,
) -> CachedTeacherLogits | None:
    if experiment_type != "student_kd":
        return None
    if smoke:
        rng = np.random.default_rng(seed)
        teacher_logits = rng.normal(0.0, 0.05, size=(len(train_df), len(labels)))
        teacher_logits[np.arange(len(train_df)), train_df["label_id"].to_numpy(dtype=int)] += 4.0
        cache_path = artifact_dir / "teacher_train_logits.npz"
        np.savez_compressed(
            cache_path,
            example_ids=train_df["example_id"].to_numpy(dtype="U64"),
            logits=teacher_logits,
            labels=train_df["label_id"].to_numpy(dtype=int),
        )
    else:
        cache_value = config.get("distillation", {}).get("teacher_train_logits")
        if not cache_value:
            raise ValueError("student_kd requires distillation.teacher_train_logits")
        cache_path = Path(cache_value)
    cache = CachedTeacherLogits.load(cache_path)
    cache.aligned(
        train_df["example_id"].astype(str).tolist(), train_df["label_id"].to_numpy(dtype=int)
    )
    return cache


def _build_loader(
    frame: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    *,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        ReliabilityDataset(frame, tokenizer, max_length),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def _maybe_limit(frame: pd.DataFrame, limit: Any, seed: int) -> pd.DataFrame:
    if limit is None or int(limit) <= 0 or int(limit) >= len(frame):
        return frame
    return stratified_sample_frame(frame, int(limit), seed)


def _linear_warmup_decay_scheduler(
    optimizer: torch.optim.Optimizer, *, total_steps: int, warmup_ratio: float
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = int(total_steps * warmup_ratio)

    def multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(step, 1) / warmup_steps
        remaining = max(total_steps - step, 0)
        return remaining / max(total_steps - warmup_steps, 1)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _save_logits(path: Path, outputs: dict[str, np.ndarray]) -> None:
    np.savez_compressed(
        path,
        example_ids=np.asarray(outputs["example_ids"], dtype="U64"),
        logits=np.asarray(outputs["logits"]),
        labels=np.asarray(outputs["labels"], dtype=int),
    )


def _save_model(model: torch.nn.Module, tokenizer: Any, path: Path, *, smoke: bool) -> None:
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    if smoke:
        write_json(path / "smoke_only.json", {"exclude_from_research_results": True})


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = np.asarray(logits, dtype=np.float64) - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _load_protocol_metadata(config: dict[str, Any]) -> dict[str, Any]:
    raw_path = config.get("tracking", {}).get("protocol_path")
    if not raw_path:
        return {}
    path = Path(raw_path)
    protocol = load_yaml(path)
    return {
        "path": str(path),
        "version": str(protocol.get("protocol_version", "unknown")),
        "status": str(protocol.get("status", "unknown")),
        "sha256": protocol_hash(protocol),
    }


def _environment_metadata() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "pandas", "peft", "pyarrow", "scikit-learn", "torch", "transformers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _data_provenance(config: dict[str, Any], *, include_test: bool) -> dict[str, Any]:
    data = config.get("data", {})
    paths = {
        "train": data.get("train_path"),
        "labels": data.get("labels_path"),
    }
    if include_test:
        paths["test"] = data.get("test_path")
    files = {}
    for name, raw_path in paths.items():
        if raw_path and Path(raw_path).is_file():
            path = Path(raw_path)
            files[name] = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
    return {
        "dataset_revision": data.get("dataset_revision"),
        "dataset_source_revision": data.get("dataset_source_revision"),
        "validation_size": data.get("validation_size"),
        "split_seed": data.get("split_seed", config.get("seed", 42)),
        "test_loaded": include_test,
        "files": files,
    }


def _artifact_index(artifact_dir: Path) -> dict[str, Any]:
    files = {}
    for path in sorted(item for item in artifact_dir.rglob("*") if item.is_file()):
        relative = path.relative_to(artifact_dir).as_posix()
        if relative == "manifest.json":
            continue
        files[relative] = {
            "size_bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
    return {"file_count": len(files), "files": files}


def refresh_artifact_manifest(artifact_dir: str | Path) -> dict[str, Any]:
    """Refresh checksums after post-training evaluation or benchmarking adds files."""
    target = Path(artifact_dir)
    manifest_path = target / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["artifacts"] = _artifact_index(target)
    write_json(manifest_path, manifest)
    return manifest["artifacts"]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _SmokeTokenizer:
    def __call__(
        self,
        text: str,
        *,
        truncation: bool,
        padding: str,
        max_length: int,
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        del truncation, padding, return_tensors
        tokens = [101]
        tokens.extend(
            int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 1900 + 100
            for word in text.lower().split()
        )
        tokens = tokens[:max_length]
        mask = [1] * len(tokens)
        tokens.extend([0] * (max_length - len(tokens)))
        mask.extend([0] * (max_length - len(mask)))
        return {
            "input_ids": torch.tensor([tokens], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
        }

    def save_pretrained(self, path: str | Path) -> None:
        write_json(Path(path) / "tokenizer_config.json", {"type": "synthetic_smoke"})


class _SmokeClassifier(torch.nn.Module):
    def __init__(self, num_labels: int, *, seed: int) -> None:
        super().__init__()
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        self.embedding = torch.nn.Embedding(2048, 24, padding_idx=0)
        self.classifier = torch.nn.Linear(24, num_labels)
        torch.random.set_rng_state(generator_state)
        self.num_labels = num_labels

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: Any
    ) -> SimpleNamespace:
        embedded = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1).to(embedded.dtype)
        pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return SimpleNamespace(logits=self.classifier(pooled))

    def save_pretrained(self, path: str | Path) -> None:
        target = ensure_dir(path)
        torch.save(self.state_dict(), target / "pytorch_model.bin")
        write_json(
            target / "config.json",
            {"model_type": "synthetic_smoke", "num_labels": self.num_labels},
        )
