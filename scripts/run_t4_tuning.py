from __future__ import annotations

import argparse
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Any

import torch
import yaml

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import load_yaml, read_json, write_json  # noqa: E402
from banknlp.data.load import download_banking77_train_only  # noqa: E402
from banknlp.experiments.budget import BudgetGuard  # noqa: E402
from banknlp.experiments.protocol import protocol_hash  # noqa: E402
from banknlp.experiments.registry import ExperimentRegistry  # noqa: E402
from banknlp.experiments.runner import refresh_artifact_manifest, run_experiment  # noqa: E402
from scripts.benchmark_models import benchmark_model  # noqa: E402
from scripts.run_t4_recovery import (  # noqa: E402
    _find_verified_completed_result,
    _restore_archive,
)
from scripts.run_t4_stages import (  # noqa: E402
    _archive_artifacts,
    _materialize_kd_config,
    _materialize_seed_config,
    _record_cost,
)

BASE_PROTOCOL_PATH = Path("configs/reliability/protocol.yaml")
TUNING_PROTOCOL_PATH = Path("configs/reliability/tuning_protocol.yaml")
TUNING_JOB_PATH = Path("jobs/tune_t4.yaml")
EXPECTED_PARENT_PROTOCOL_SHA256 = (
    "8cba0544bbe1be33b5bc5194c8ca319cb5f801781dea819fd82a804c62c998a1"
)
TUNING_DEADLINE_SECONDS = 75 * 60
TUNING_BUDGET_RUB = 150.0


def main(resume_archive: Path) -> None:
    _install_deadline()
    preflight = validate_tuning_inputs()
    write_json("artifacts/cloud_tuning_preflight.json", preflight)
    if not resume_archive.is_file():
        raise FileNotFoundError(f"Missing verified recovery archive: {resume_archive}")
    _restore_archive(resume_archive, Path("artifacts"))
    _snapshot_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T4 tuning")
    if not Path("data/processed/train.parquet").exists():
        download_banking77_train_only("data/processed")

    base_results, teacher_logits = _verified_base_results()
    guard = BudgetGuard(
        instance_type="gt4.1",
        budget_rub=TUNING_BUDGET_RUB,
        hard_runtime_hours=1.25,
    )
    started = time.monotonic()
    tuning_results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    planned = [
        (
            "lora_e15",
            _materialize_tuning_config(
                Path("configs/reliability/lora_r8.yaml"),
                name="distilbert_lora_r8_e15",
                seed=42,
                epochs=15,
            ),
            15 * 60.0,
        ),
        (
            "student_e25",
            _materialize_tuning_config(
                Path("configs/reliability/student.yaml"),
                name="bert_tiny_student_e25",
                seed=42,
                epochs=25,
            ),
            5 * 60.0,
        ),
        (
            "student_e25_seed43",
            _materialize_tuning_config(
                Path("configs/reliability/student.yaml"),
                name="bert_tiny_student_e25_seed43",
                seed=43,
                epochs=25,
            ),
            5 * 60.0,
        ),
    ]
    for alpha_ce, temperature in ((0.75, 2.0), (0.90, 2.0), (0.75, 4.0)):
        suffix = f"a{int(alpha_ce * 100)}_t{int(temperature)}"
        planned.append(
            (
                f"student_kd_{suffix}",
                _materialize_tuning_config(
                    Path("configs/reliability/student_kd.yaml"),
                    name=f"bert_tiny_student_kd_{suffix}",
                    seed=42,
                    epochs=15,
                    teacher_logits=teacher_logits,
                    alpha_ce=alpha_ce,
                    temperature=temperature,
                ),
                5 * 60.0,
            )
        )

    kd_seed42: list[dict[str, Any]] = []
    for stage, config_path, forecast in planned:
        result = _attempt_stage(guard, started, stage, config_path, forecast, errors)
        if result is None:
            continue
        tuning_results.append(result)
        if stage.startswith("student_kd_"):
            kd_seed42.append(result)

    if kd_seed42:
        best_kd = max(kd_seed42, key=_macro_f1)
        best_config = load_yaml(Path(best_kd["artifact_dir"]) / "config.yaml")
        repeated = _materialize_tuning_mapping(
            best_config,
            name=f"{best_config['experiment']['name']}_seed43",
            seed=43,
        )
        result = _attempt_stage(
            guard,
            started,
            "student_kd_best_seed43",
            repeated,
            5 * 60.0,
            errors,
        )
        if result is not None:
            tuning_results.append(result)

    benchmark_results = _benchmark_representatives(
        base_results,
        tuning_results,
        guard,
        started,
        errors,
    )
    summary = {
        "status": "completed" if not errors else "completed_with_stage_errors",
        "selection_split": "validation",
        "test_loaded": False,
        "tuning_results": [_result_summary(result) for result in tuning_results],
        "benchmarks": benchmark_results,
        "errors": errors,
    }
    if kd_seed42:
        summary["selected_kd_seed42"] = _result_summary(max(kd_seed42, key=_macro_f1))
    write_json("artifacts/tuning_summary.json", summary)


def validate_tuning_inputs() -> dict[str, Any]:
    parent_hash = protocol_hash(load_yaml(BASE_PROTOCOL_PATH))
    if parent_hash != EXPECTED_PARENT_PROTOCOL_SHA256:
        raise RuntimeError("Parent training protocol changed before validation tuning")
    tuning = load_yaml(TUNING_PROTOCOL_PATH)
    if tuning.get("parent_protocol_sha256") != parent_hash:
        raise RuntimeError("Tuning protocol does not reference the frozen parent protocol")
    if tuning.get("test_gate", {}).get("evaluate_during_tuning") is not False:
        raise RuntimeError("Tuning protocol must keep official test evaluation disabled")
    job = load_yaml(TUNING_JOB_PATH)
    expected_command = "python scripts/run_t4_tuning.py --resume-archive ${RESUME_ARCHIVE}"
    if job.get("cmd") != expected_command:
        raise RuntimeError("Tuning job command is not the approved guarded runner")
    if job.get("cloud-instance-types") != ["gt4.1"]:
        raise RuntimeError("Tuning job must use gt4.1")
    staged = {
        "artifacts/reliability_t4_resume.tar.gz": "RESUME_ARCHIVE"
    } in job.get("inputs", [])
    if not staged:
        raise RuntimeError("Tuning job must stage the verified recovery archive")
    return {
        "status": "passed",
        "parent_protocol_sha256": parent_hash,
        "tuning_protocol_sha256": protocol_hash(tuning),
        "test_evaluation_enabled": False,
        "instance_type": "gt4.1",
        "budget_rub": TUNING_BUDGET_RUB,
    }


def _verified_base_results() -> tuple[dict[str, dict[str, Any]], Path]:
    expected_hash = protocol_hash(load_yaml(BASE_PROTOCOL_PATH))
    registry = ExperimentRegistry(Path("artifacts"))
    results: dict[str, dict[str, Any]] = {}
    for stage, config_path in (
        ("teacher", Path("configs/reliability/teacher.yaml")),
        ("lora", Path("configs/reliability/lora_r8.yaml")),
        ("student", Path("configs/reliability/student.yaml")),
    ):
        result, invalid = _find_verified_completed_result(
            registry, stage, config_path, expected_hash
        )
        if result is None:
            raise RuntimeError(f"Verified archive has no reusable {stage}: {invalid}")
        results[stage] = result
    teacher_logits = Path(results["teacher"]["artifact_dir"]) / "train_logits.npz"
    kd_config = _materialize_kd_config(teacher_logits)
    kd_result, invalid = _find_verified_completed_result(
        registry, "student_kd", kd_config, expected_hash
    )
    if kd_result is None:
        raise RuntimeError(f"Verified archive has no reusable student_kd: {invalid}")
    results["student_kd"] = kd_result
    for stage, source, logits in (
        ("student_seed43", Path("configs/reliability/student.yaml"), None),
        ("student_kd_seed43", Path("configs/reliability/student_kd.yaml"), teacher_logits),
    ):
        runtime = _materialize_seed_config(source, 43, logits)
        result, _ = _find_verified_completed_result(registry, stage, runtime, expected_hash)
        if result is not None:
            results[stage] = result
    return results, teacher_logits


def _materialize_tuning_config(
    source: Path,
    *,
    name: str,
    seed: int,
    epochs: int,
    teacher_logits: Path | None = None,
    alpha_ce: float | None = None,
    temperature: float | None = None,
) -> Path:
    config = load_yaml(source)
    config["training"]["epochs"] = epochs
    if teacher_logits is not None:
        config["distillation"]["teacher_train_logits"] = str(teacher_logits)
    if alpha_ce is not None:
        config["distillation"]["alpha_ce"] = alpha_ce
    if temperature is not None:
        config["distillation"]["temperature"] = temperature
    return _materialize_tuning_mapping(config, name=name, seed=seed)


def _materialize_tuning_mapping(
    config: dict[str, Any], *, name: str, seed: int
) -> Path:
    config["seed"] = seed
    config["experiment"]["name"] = name
    config["evaluation"]["evaluate_test"] = False
    config["tracking"]["protocol_path"] = str(TUNING_PROTOCOL_PATH)
    target = Path("artifacts/runtime_tuning") / f"{name}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    return target


def _attempt_stage(
    guard: BudgetGuard,
    job_started: float,
    stage: str,
    config_path: Path,
    forecast_seconds: float,
    errors: list[dict[str, str]],
) -> dict[str, Any] | None:
    elapsed = time.monotonic() - job_started
    if not guard.may_start(elapsed, forecast_seconds, optional=False):
        errors.append({"stage": stage, "error": "budget guard refused stage"})
        return None
    stage_started = time.monotonic()
    try:
        result = run_experiment(config_path, smoke=False, allow_test=False, resume=True)
    except Exception as exc:  # preserve other tuning candidates and the archive
        duration = time.monotonic() - stage_started
        _record_cost(guard, f"__{stage}__", stage, duration, time.monotonic() - job_started, "failed")
        errors.append({"stage": stage, "error": f"{type(exc).__name__}: {exc}"})
        return None
    duration = time.monotonic() - stage_started
    _record_cost(
        guard,
        result["run_id"],
        stage,
        duration,
        time.monotonic() - job_started,
        result["status"],
    )
    return result


def _benchmark_representatives(
    base: dict[str, dict[str, Any]],
    tuned: list[dict[str, Any]],
    guard: BudgetGuard,
    job_started: float,
    errors: list[dict[str, str]],
) -> list[dict[str, Any]]:
    lora = [base["lora"], *[item for item in tuned if "lora" in _model_name(item)]]
    students = [
        base["student"],
        *([base["student_seed43"]] if "student_seed43" in base else []),
        *[item for item in tuned if "student_e25" in _model_name(item)],
    ]
    representatives = {
        "teacher": base["teacher"],
        "lora": max(lora, key=_macro_f1),
        "student": max(students, key=_macro_f1),
    }
    rows = []
    for family, result in representatives.items():
        if not guard.may_start(time.monotonic() - job_started, 3 * 60.0, optional=False):
            errors.append({"stage": f"benchmark_{family}", "error": "budget guard refused benchmark"})
            continue
        checkpoint = Path(result["artifact_dir"]) / "checkpoint"
        output = Path(result["artifact_dir"]) / "benchmark.json"
        benchmark_started = time.monotonic()
        try:
            benchmark_model(checkpoint=checkpoint, output=output, device="cuda")
            status = "completed"
            refresh_artifact_manifest(result["artifact_dir"])
        except Exception as exc:  # benchmarks must not discard completed training
            status = "failed"
            message = f"{type(exc).__name__}: {exc}"
            write_json(Path(result["artifact_dir"]) / "benchmark_error.json", {"error": message})
            refresh_artifact_manifest(result["artifact_dir"])
            errors.append({"stage": f"benchmark_{family}", "error": message})
        duration = time.monotonic() - benchmark_started
        _record_cost(
            guard,
            result["run_id"],
            f"benchmark_{family}",
            duration,
            time.monotonic() - job_started,
            status,
        )
        rows.append({"family": family, "run_id": result["run_id"], "status": status})
    return rows


def _macro_f1(result: dict[str, Any]) -> float:
    return float(read_json(Path(result["artifact_dir"]) / "metrics.json")["best_val_macro_f1"])


def _model_name(result: dict[str, Any]) -> str:
    config = load_yaml(Path(result["artifact_dir"]) / "config.yaml")
    return str(config["experiment"]["name"])


def _result_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": result["run_id"],
        "model_name": _model_name(result),
        "val_macro_f1": _macro_f1(result),
    }


def _snapshot_inputs() -> None:
    target = Path("artifacts/frozen_inputs")
    target.mkdir(parents=True, exist_ok=True)
    for source in (TUNING_PROTOCOL_PATH, TUNING_JOB_PATH, Path("jobs/t4_requirements.txt")):
        shutil.copy2(source, target / source.name)


def _raise_deadline(_signum: int, _frame: object) -> None:
    raise TimeoutError("T4 validation tuning reached its 75-minute deadline")


def _install_deadline() -> None:
    signal.signal(signal.SIGTERM, _raise_deadline)
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _raise_deadline)
        signal.alarm(TUNING_DEADLINE_SECONDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run validation-only T4 tuning.")
    parser.add_argument("--resume-archive", type=Path, required=True)
    arguments = parser.parse_args()
    process_started = time.monotonic()
    final_status = "failed"
    try:
        main(arguments.resume_archive)
        final_status = "completed"
    except (KeyboardInterrupt, TimeoutError):
        final_status = "interrupted"
        raise
    finally:
        guard = BudgetGuard(
            instance_type="gt4.1",
            budget_rub=TUNING_BUDGET_RUB,
            hard_runtime_hours=1.25,
        )
        elapsed = time.monotonic() - process_started
        _record_cost(guard, "__tuning_job__", "tuning_job_total", elapsed, elapsed, final_status)
        _archive_artifacts(
            Path(os.environ.get("ARTIFACTS", "artifacts/reliability_t4_tuning_artifacts.tar.gz"))
        )

