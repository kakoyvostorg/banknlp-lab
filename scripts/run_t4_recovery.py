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

import torch

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import load_yaml, read_json, write_json  # noqa: E402
from banknlp.data.load import download_banking77_train_only  # noqa: E402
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
REUSED_CONFIGS = (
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
    completed = [
        _verified_completed_result(registry, stage, config_path, expected_protocol_hash)
        for stage, config_path in REUSED_CONFIGS
    ]
    teacher_logits = Path(completed[0]["artifact_dir"]) / "train_logits.npz"

    guard = BudgetGuard(
        instance_type="gt4.1",
        budget_rub=RECOVERY_BUDGET_RUB,
        hard_runtime_hours=1.0,
    )
    started = time.monotonic()
    forecasts = [5 * 60.0]

    kd_config = _materialize_kd_config(teacher_logits)
    result = _run_stage(guard, started, "student_kd", kd_config)
    completed.append(result)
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
        result = _run_stage(guard, started, stage, runtime_config)
        completed.append(result)
        forecasts.append(float(result["stage_elapsed_seconds"]))
        forecast = sum(forecasts) / len(forecasts)

    for result in completed:
        if guard.save_only(time.monotonic() - started):
            break
        checkpoint = Path(result["artifact_dir"]) / "checkpoint"
        if not checkpoint.exists():
            continue
        subprocess.run(
            [
                sys.executable,
                "scripts/benchmark_models.py",
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(Path(result["artifact_dir"]) / "benchmark.json"),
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


def _verified_completed_result(
    registry: ExperimentRegistry,
    stage: str,
    config_path: Path,
    expected_protocol_hash: str,
) -> dict[str, Any]:
    config = load_yaml(config_path)
    model_name = str(config["experiment"]["name"])
    revision = str(config["model"]["pretrained_model_revision"])
    matches = [
        row
        for row in registry.read_rows()
        if row["model_name"] == model_name and row["status"] == "completed"
    ]
    if not matches:
        raise RuntimeError(f"Resume archive has no completed {stage} run")
    row = matches[-1]
    artifact_dir = Path(row["artifact_dir"])
    manifest = read_json(artifact_dir / "manifest.json")
    if manifest.get("protocol_sha256") != expected_protocol_hash:
        raise RuntimeError(f"Protocol hash mismatch in restored {stage} run")
    if manifest.get("model_revision") != revision:
        raise RuntimeError(f"Model revision mismatch in restored {stage} run")
    if manifest.get("data", {}).get("test_loaded") is not False:
        raise RuntimeError(f"Restored {stage} run unexpectedly accessed test data")
    current_train_hash = _sha256(Path(config["data"]["train_path"]))
    restored_train_hash = manifest.get("data", {}).get("files", {}).get("train", {}).get("sha256")
    if current_train_hash != restored_train_hash:
        raise RuntimeError(f"Training data hash mismatch in restored {stage} run")
    _verify_artifact_checksums(artifact_dir, manifest)
    required = [artifact_dir / "checkpoint", artifact_dir / "val_logits.npz"]
    if stage == "teacher":
        required.append(artifact_dir / "train_logits.npz")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Restored {stage} artifacts are incomplete: {missing}")
    return {
        "run_id": row["run_id"],
        "status": "completed",
        "skipped": True,
        "restored_from_prior_job": True,
        "artifact_dir": str(artifact_dir),
    }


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
