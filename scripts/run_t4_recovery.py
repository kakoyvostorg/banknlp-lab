from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import load_yaml, read_json, write_json  # noqa: E402
from banknlp.data.ids import attach_stable_ids  # noqa: E402
from banknlp.data.load import download_banking77_train_only  # noqa: E402
from banknlp.data.preprocess import preprocess_frame, validate_columns  # noqa: E402
from banknlp.data.splits import (  # noqa: E402
    stratified_sample_frame,
    stratified_train_validation_split,
)
from banknlp.experiments.budget import BudgetGuard  # noqa: E402
from banknlp.experiments.protocol import protocol_hash, validate_cloud_preflight  # noqa: E402
from banknlp.experiments.registry import ExperimentRegistry  # noqa: E402
from banknlp.experiments.runner import refresh_artifact_manifest, run_experiment  # noqa: E402
from scripts.preflight_cloud_training import CONFIG_PATHS, PROTOCOL_PATH  # noqa: E402
from scripts.run_t4_stages import (  # noqa: E402
    _archive_artifacts,
    _materialize_kd_config,
    _materialize_seed_config,
    _record_cost,
)

RECOVERY_JOB_PATH = Path("jobs/resume_t4.yaml")
RECOVERY_DEADLINE_SECONDS = 60 * 60
RECOVERY_BUDGET_RUB = 170.0
REQUIRED_REUSED_CONFIGS = (
    ("teacher", Path("configs/reliability/teacher.yaml")),
    ("lora", Path("configs/reliability/lora_r8.yaml")),
    ("student", Path("configs/reliability/student.yaml")),
)


def main(resume_archive: Path) -> None:
    _install_deadline()
    preflight = validate_cloud_preflight(PROTOCOL_PATH, CONFIG_PATHS, RECOVERY_JOB_PATH)
    write_json("artifacts/cloud_recovery_preflight.json", preflight)
    if not resume_archive.is_file():
        raise FileNotFoundError(
            f"--resume-archive must point to a prior T4 artifact archive: {resume_archive}"
        )
    _restore_archive(resume_archive, Path("artifacts"))
    shutil.copy2(RECOVERY_JOB_PATH, "artifacts/frozen_inputs/resume_t4.yaml")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the T4 recovery runner")
    if not Path("data/processed/train.parquet").exists():
        download_banking77_train_only("data/processed")

    expected_protocol_hash = protocol_hash(load_yaml(PROTOCOL_PATH))
    registry = ExperimentRegistry(Path("artifacts"))
    completed = []
    for stage, config_path in REQUIRED_REUSED_CONFIGS:
        result, invalid = _find_verified_completed_result(
            registry, stage, config_path, expected_protocol_hash
        )
        if result is None:
            details = "; ".join(reason for _, reason in invalid) or "no completed match"
            raise RuntimeError(f"Resume archive has no valid completed {stage} run: {details}")
        completed.append(result)
    teacher_logits = Path(completed[0]["artifact_dir"]) / "train_logits.npz"

    guard = BudgetGuard(
        instance_type="gt4.1",
        budget_rub=RECOVERY_BUDGET_RUB,
        hard_runtime_hours=1.0,
    )
    started = time.monotonic()
    forecasts = [5 * 60.0]

    kd_config = _materialize_kd_config(teacher_logits)
    result, invalid = _find_verified_completed_result(
        registry, "student_kd", kd_config, expected_protocol_hash
    )
    _invalidate_runs(registry, invalid)
    if result is None:
        result = _run_stage(guard, started, "student_kd", kd_config)
    completed.append(result)
    if "stage_elapsed_seconds" in result:
        forecasts.append(float(result["stage_elapsed_seconds"]))

    optional_stages = (
        ("student_seed43", Path("configs/reliability/student.yaml"), None),
        ("student_kd_seed43", Path("configs/reliability/student_kd.yaml"), teacher_logits),
    )
    forecast = sum(forecasts) / len(forecasts)
    run_repeated_pair = guard.may_start(
        time.monotonic() - started, 2.0 * forecast, optional=True
    )
    for stage, source, cached_logits in optional_stages:
        if not run_repeated_pair:
            break
        elapsed = time.monotonic() - started
        if not guard.may_start(elapsed, forecast, optional=True):
            break
        runtime_config = _materialize_seed_config(source, 43, cached_logits)
        result, invalid = _find_verified_completed_result(
            registry, stage, runtime_config, expected_protocol_hash
        )
        _invalidate_runs(registry, invalid)
        if result is None:
            result = _run_stage(guard, started, stage, runtime_config)
        completed.append(result)
        if "stage_elapsed_seconds" in result:
            forecasts.append(float(result["stage_elapsed_seconds"]))
        forecast = sum(forecasts) / len(forecasts)

    for result in completed:
        if guard.save_only(time.monotonic() - started):
            break
        checkpoint = Path(result["artifact_dir"]) / "checkpoint"
        if not checkpoint.exists():
            continue
        benchmark_path = Path(result["artifact_dir"]) / "benchmark.json"
        if benchmark_path.exists():
            continue
        subprocess.run(
            [
                sys.executable,
                "scripts/benchmark_models.py",
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(benchmark_path),
                "--device",
                "cuda",
            ],
            check=True,
        )
        refresh_artifact_manifest(result["artifact_dir"])


def _run_stage(
    guard: BudgetGuard,
    job_started: float,
    stage: str,
    config_path: Path,
) -> dict[str, Any]:
    elapsed = time.monotonic() - job_started
    if not guard.may_start(elapsed, 10 * 60.0, optional=False):
        raise RuntimeError(f"Recovery budget guard refused to start {stage}")
    stage_started = time.monotonic()
    result = run_experiment(config_path, smoke=False, allow_test=False, resume=True)
    duration = time.monotonic() - stage_started
    _record_cost(
        guard,
        result["run_id"],
        stage,
        duration,
        time.monotonic() - job_started,
        result["status"],
    )
    return {**result, "stage_elapsed_seconds": duration}


def _find_verified_completed_result(
    registry: ExperimentRegistry,
    stage: str,
    config_path: Path,
    expected_protocol_hash: str,
    *,
    verify_train_file_hash: bool = True,
) -> tuple[dict[str, Any] | None, list[tuple[dict[str, str], str]]]:
    config = load_yaml(config_path)
    model_name = str(config["experiment"]["name"])
    seed = str(config.get("seed", 42))
    matches = [
        row
        for row in registry.read_rows()
        if row["model_name"] == model_name
        and row["seed"] == seed
        and row["status"] == "completed"
    ]
    invalid: list[tuple[dict[str, str], str]] = []
    for row in reversed(matches):
        try:
            return (
                _verify_completed_row(
                    registry.artifact_root,
                    row,
                    stage,
                    config,
                    expected_protocol_hash,
                    verify_train_file_hash=verify_train_file_hash,
                ),
                invalid,
            )
        except RuntimeError as exc:
            invalid.append((row, str(exc)))
    return None, invalid


def _verify_completed_row(
    artifact_root: Path,
    row: dict[str, str],
    stage: str,
    config: dict[str, Any],
    expected_protocol_hash: str,
    *,
    verify_train_file_hash: bool,
) -> dict[str, Any]:
    revision = str(config["model"]["pretrained_model_revision"])
    artifact_dir = artifact_root / "runs" / row["run_id"]
    manifest = read_json(artifact_dir / "manifest.json")
    if manifest.get("protocol_sha256") != expected_protocol_hash:
        raise RuntimeError(f"Protocol hash mismatch in restored {stage} run")
    if manifest.get("model_revision") != revision:
        raise RuntimeError(f"Model revision mismatch in restored {stage} run")
    if manifest.get("data", {}).get("test_loaded") is not False:
        raise RuntimeError(f"Restored {stage} run unexpectedly accessed test data")
    stored_config = load_yaml(artifact_dir / "config.yaml")
    expected_split_seed = int(config.get("data", {}).get("split_seed", config.get("seed", 42)))
    stored_split_seed = int(
        stored_config.get("data", {}).get("split_seed", stored_config.get("seed", 42))
    )
    if stored_split_seed != expected_split_seed:
        raise RuntimeError(
            f"Restored {stage} run used split seed {stored_split_seed}, expected {expected_split_seed}"
        )
    if int(stored_config.get("seed", 42)) != int(config.get("seed", 42)):
        raise RuntimeError(f"Training seed mismatch in restored {stage} run")
    for section in ("experiment", "model", "training", "lora"):
        if stored_config.get(section) != config.get(section):
            raise RuntimeError(f"{section} config mismatch in restored {stage} run")
    for key in (
        "dataset_revision",
        "dataset_source_revision",
        "validation_size",
        "limit_train_samples",
    ):
        if stored_config.get("data", {}).get(key) != config.get("data", {}).get(key):
            raise RuntimeError(f"data.{key} mismatch in restored {stage} run")
    stored_distillation = dict(stored_config.get("distillation", {}))
    expected_distillation = dict(config.get("distillation", {}))
    stored_distillation.pop("teacher_train_logits", None)
    expected_distillation.pop("teacher_train_logits", None)
    if stored_distillation != expected_distillation:
        raise RuntimeError(f"distillation config mismatch in restored {stage} run")
    current_train_hash = _sha256(Path(config["data"]["train_path"]))
    restored_train_hash = manifest.get("data", {}).get("files", {}).get("train", {}).get("sha256")
    if verify_train_file_hash and current_train_hash != restored_train_hash:
        raise RuntimeError(f"Training data hash mismatch in restored {stage} run")
    _verify_artifact_checksums(artifact_dir, manifest)
    required = [artifact_dir / "checkpoint", artifact_dir / "val_logits.npz"]
    if stage == "teacher":
        required.append(artifact_dir / "train_logits.npz")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Restored {stage} artifacts are incomplete: {missing}")
    _verify_partition_ids(artifact_dir, config, require_train_logits=stage == "teacher")
    return {
        "run_id": row["run_id"],
        "status": "completed",
        "skipped": True,
        "restored_from_prior_job": True,
        "artifact_dir": str(artifact_dir),
    }


def _verify_partition_ids(
    artifact_dir: Path, config: dict[str, Any], *, require_train_logits: bool
) -> None:
    expected_train_ids, expected_val_ids = _expected_partition_ids(config)
    with np.load(artifact_dir / "val_logits.npz", allow_pickle=False) as payload:
        actual_val_ids = [str(value) for value in payload["example_ids"].tolist()]
    if actual_val_ids != expected_val_ids:
        raise RuntimeError("validation example IDs do not match the frozen split")
    if require_train_logits:
        with np.load(artifact_dir / "train_logits.npz", allow_pickle=False) as payload:
            actual_train_ids = [str(value) for value in payload["example_ids"].tolist()]
        if actual_train_ids != expected_train_ids:
            raise RuntimeError("teacher-logit example IDs do not match the frozen training split")


def _expected_partition_ids(config: dict[str, Any]) -> tuple[list[str], list[str]]:
    data = config["data"]
    split_seed = int(data.get("split_seed", config.get("seed", 42)))
    frame = preprocess_frame(pd.read_parquet(data["train_path"]))
    validate_columns(frame)
    frame = attach_stable_ids(frame, split="train")
    limit = data.get("limit_train_samples")
    if limit is not None and 0 < int(limit) < len(frame):
        frame = stratified_sample_frame(frame, int(limit), split_seed)
    train, validation = stratified_train_validation_split(
        frame,
        validation_size=float(data.get("validation_size", 0.1)),
        seed=split_seed,
    )
    return (
        train["example_id"].astype(str).tolist(),
        validation["example_id"].astype(str).tolist(),
    )


def _invalidate_runs(
    registry: ExperimentRegistry, invalid: list[tuple[dict[str, str], str]]
) -> None:
    for row, reason in invalid:
        registry.invalidate(row["run_id"], reason=f"Protocol-invalid run: {reason}")


def _verify_artifact_checksums(artifact_dir: Path, manifest: dict[str, Any]) -> None:
    files = manifest.get("artifacts", {}).get("files", {})
    if not files:
        raise RuntimeError(f"Restored run has no artifact checksum index: {artifact_dir}")
    for relative, metadata in files.items():
        path = artifact_dir / relative
        if not path.is_file() or _sha256(path) != metadata.get("sha256"):
            raise RuntimeError(f"Restored artifact checksum mismatch: {path}")


def _restore_archive(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    target_root = target.resolve()
    with tarfile.open(source, "r:gz") as archive:
        for member in archive.getmembers():
            destination = (target / member.name).resolve()
            if destination != target_root and target_root not in destination.parents:
                raise ValueError(f"Unsafe resume archive member: {member.name}")
        archive.extractall(target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raise_deadline(_signum: int, _frame: object) -> None:
    raise TimeoutError("T4 recovery job reached its one-hour deadline")


def _install_deadline() -> None:
    signal.signal(signal.SIGTERM, _raise_deadline)
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _raise_deadline)
        signal.alarm(RECOVERY_DEADLINE_SECONDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Resume the missing T4 reliability stages from a verified artifact archive."
    )
    parser.add_argument("--resume-archive", type=Path, required=True)
    args = parser.parse_args()
    process_started = time.monotonic()
    final_status = "failed"
    try:
        main(args.resume_archive)
        final_status = "completed"
    except (KeyboardInterrupt, TimeoutError):
        final_status = "interrupted"
        raise
    finally:
        guard = BudgetGuard(
            instance_type="gt4.1",
            budget_rub=RECOVERY_BUDGET_RUB,
            hard_runtime_hours=1.0,
        )
        job_elapsed = time.monotonic() - process_started
        _record_cost(
            guard,
            "__recovery_job__",
            "recovery_job_total",
            job_elapsed,
            job_elapsed,
            final_status,
        )
        _archive_artifacts(
            Path(
                os.environ.get(
                    "ARTIFACTS",
                    "artifacts/reliability_t4_recovery_artifacts.tar.gz",
                )
            )
        )
