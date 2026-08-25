from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch
import yaml

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import write_json  # noqa: E402
from banknlp.data.load import download_banking77_train_only  # noqa: E402
from banknlp.experiments.budget import BudgetGuard, append_cost_ledger  # noqa: E402
from banknlp.experiments.protocol import validate_cloud_preflight  # noqa: E402
from banknlp.experiments.runner import refresh_artifact_manifest, run_experiment  # noqa: E402
from scripts.preflight_cloud_training import CONFIG_PATHS, JOB_PATH, PROTOCOL_PATH  # noqa: E402

T4_DEADLINE_SECONDS = 4 * 60 * 60 + 50 * 60


def main() -> None:
    _install_deadline()
    preflight = validate_cloud_preflight(PROTOCOL_PATH, CONFIG_PATHS, JOB_PATH)
    _snapshot_frozen_inputs(preflight)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the T4 stage runner")
    if not Path("data/processed/train.parquet").exists():
        # Training never downloads or opens the official test split.
        download_banking77_train_only("data/processed")
    guard = BudgetGuard(instance_type="gt4.1", budget_rub=1000.0, hard_runtime_hours=5.0)
    started = time.monotonic()
    completed: list[dict] = []
    forecasts = [60 * 60.0]
    stages = [
        ("teacher", Path("configs/reliability/teacher.yaml")),
        ("lora", Path("configs/reliability/lora_r8.yaml")),
        ("student", Path("configs/reliability/student.yaml")),
    ]
    teacher_logits: Path | None = None

    for stage, config_path in stages:
        elapsed = time.monotonic() - started
        forecast = sum(forecasts) / len(forecasts)
        if guard.save_only(elapsed) or not guard.may_start(elapsed, forecast, optional=False):
            break
        stage_started = time.monotonic()
        result = run_experiment(config_path, smoke=False, allow_test=False, resume=True)
        duration = time.monotonic() - stage_started
        forecasts.append(duration)
        completed.append(result)
        if stage == "teacher":
            teacher_logits = Path(result["artifact_dir"]) / "train_logits.npz"
        _record_cost(
            guard,
            result["run_id"],
            stage,
            duration,
            time.monotonic() - started,
            result["status"],
        )

    if (
        teacher_logits
        and teacher_logits.exists()
        and not guard.save_only(time.monotonic() - started)
    ):
        kd_config = _materialize_kd_config(teacher_logits)
        elapsed = time.monotonic() - started
        forecast = sum(forecasts) / len(forecasts)
        if guard.may_start(elapsed, forecast, optional=False):
            stage_started = time.monotonic()
            result = run_experiment(kd_config, smoke=False, allow_test=False, resume=True)
            forecasts.append(time.monotonic() - stage_started)
            completed.append(result)
            _record_cost(
                guard,
                result["run_id"],
                "student_kd",
                time.monotonic() - stage_started,
                time.monotonic() - started,
                result["status"],
            )

    if teacher_logits and teacher_logits.exists():
        elapsed = time.monotonic() - started
        forecast = sum(forecasts) / len(forecasts)
        run_repeated_pair = guard.may_start(elapsed, 2.0 * forecast, optional=True)
        optional_stages = (
            ("student_seed43", Path("configs/reliability/student.yaml"), None),
            ("student_kd_seed43", Path("configs/reliability/student_kd.yaml"), teacher_logits),
        )
        for stage, source, cached_logits in optional_stages:
            if not run_repeated_pair:
                break
            elapsed = time.monotonic() - started
            forecast = sum(forecasts) / len(forecasts)
            if guard.save_only(elapsed) or not guard.may_start(elapsed, forecast, optional=True):
                break
            runtime_config = _materialize_seed_config(source, 43, cached_logits)
            stage_started = time.monotonic()
            result = run_experiment(runtime_config, smoke=False, allow_test=False, resume=True)
            forecasts.append(time.monotonic() - stage_started)
            completed.append(result)
            _record_cost(
                guard,
                result["run_id"],
                stage,
                time.monotonic() - stage_started,
                time.monotonic() - started,
                result["status"],
            )

    if not guard.save_only(time.monotonic() - started):
        for result in completed:
            checkpoint = Path(result.get("artifact_dir", "")) / "checkpoint"
            if checkpoint.exists():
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


def _raise_deadline(_signum: int, _frame: object) -> None:
    raise TimeoutError("T4 job received its deadline signal; saving completed artifacts")


def _install_deadline() -> None:
    signal.signal(signal.SIGTERM, _raise_deadline)
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _raise_deadline)
        signal.alarm(T4_DEADLINE_SECONDS)


def _materialize_kd_config(teacher_logits: Path) -> Path:
    source = Path("configs/reliability/student_kd.yaml")
    with source.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["distillation"]["teacher_train_logits"] = str(teacher_logits)
    target = Path("artifacts/runtime_student_kd.yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return target


def _materialize_seed_config(source: Path, seed: int, teacher_logits: Path | None) -> Path:
    with source.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["seed"] = seed
    config["experiment"]["name"] = f"{config['experiment']['name']}_seed{seed}"
    if teacher_logits is not None:
        config["distillation"]["teacher_train_logits"] = str(teacher_logits)
    target = Path("artifacts") / f"runtime_{source.stem}_seed{seed}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return target


def _record_cost(
    guard: BudgetGuard,
    run_id: str,
    stage: str,
    stage_elapsed_seconds: float,
    job_elapsed_seconds: float,
    status: str,
) -> None:
    append_cost_ledger(
        "artifacts/cost_ledger.csv",
        {
            "run_id": run_id,
            "stage": stage,
            "instance_type": guard.instance_type,
            "elapsed_seconds": stage_elapsed_seconds,
            "job_elapsed_seconds": job_elapsed_seconds,
            "rate_rub_per_hour": guard.hourly_rate,
            "estimated_cost_rub": guard.projected_cost(stage_elapsed_seconds),
            "cumulative_estimated_cost_rub": guard.projected_cost(job_elapsed_seconds),
            "status": status,
        },
    )


def _snapshot_frozen_inputs(preflight: dict) -> None:
    target = Path("artifacts/frozen_inputs")
    target.mkdir(parents=True, exist_ok=True)
    for source in [PROTOCOL_PATH, JOB_PATH, *CONFIG_PATHS, Path("jobs/t4_requirements.txt")]:
        shutil.copy2(source, target / source.name)
    write_json("artifacts/cloud_preflight.json", preflight)


def _archive_artifacts(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        candidates = (
            "artifacts/experiments.csv",
            "artifacts/cost_ledger.csv",
            "artifacts/cloud_preflight.json",
            "artifacts/cloud_recovery_preflight.json",
            "artifacts/frozen_inputs",
            "artifacts/runs",
        )
        for candidate in candidates:
            path = Path(candidate)
            if path.exists():
                archive.add(path, arcname=path.relative_to("artifacts"))


if __name__ == "__main__":
    process_started = time.monotonic()
    final_status = "failed"
    try:
        main()
        final_status = "completed"
    except (KeyboardInterrupt, TimeoutError):
        final_status = "interrupted"
        raise
    finally:
        guard = BudgetGuard(instance_type="gt4.1", budget_rub=1000.0, hard_runtime_hours=5.0)
        job_elapsed = time.monotonic() - process_started
        _record_cost(
            guard,
            "__job__",
            "job_total",
            job_elapsed,
            job_elapsed,
            final_status,
        )
        _archive_artifacts(
            Path(
                os.environ.get(
                    "ARTIFACTS",
                    "artifacts/reliability_t4_artifacts.tar.gz",
                )
            )
        )
