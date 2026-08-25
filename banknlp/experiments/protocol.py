from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from banknlp.config import load_yaml

EXACT_REVISION = re.compile(r"^[0-9a-f]{40}$")
REQUIRED_EXPERIMENTS = ("teacher", "lora", "student", "student_kd")


def protocol_hash(protocol: dict[str, Any]) -> str:
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_experiment_config(
    config: dict[str, Any], protocol: dict[str, Any]
) -> list[str]:
    """Return reproducibility/leakage violations for one frozen experiment config."""
    errors: list[str] = []
    experiment_type = str(config.get("experiment", {}).get("type", ""))
    if experiment_type not in REQUIRED_EXPERIMENTS:
        return [f"unsupported frozen experiment type: {experiment_type!r}"]

    dataset = protocol["dataset"]
    data_config = config.get("data", {})
    _expect(errors, "data.dataset_revision", data_config.get("dataset_revision"), dataset["revision"])
    _expect(
        errors,
        "data.dataset_source_revision",
        data_config.get("dataset_source_revision"),
        dataset["source_revision"],
    )
    _expect(errors, "data.validation_size", data_config.get("validation_size"), dataset["validation_size"])
    _expect(errors, "data.split_seed", data_config.get("split_seed"), dataset["split_seed"])
    _expect(
        errors,
        "evaluation.selection_metric",
        config.get("evaluation", {}).get("selection_metric"),
        protocol["selection"]["checkpoint_metric"],
    )
    if config.get("evaluation", {}).get("evaluate_test") is not False:
        errors.append("evaluation.evaluate_test must remain false during cloud training")

    frozen_model = protocol["models"][experiment_type]
    _expect(errors, "seed", config.get("seed"), frozen_model["seed"])
    model_config = config.get("model", {})
    _expect(
        errors,
        "model.pretrained_model_name",
        model_config.get("pretrained_model_name"),
        frozen_model["name"],
    )
    revision = model_config.get("pretrained_model_revision")
    _expect(errors, "model.pretrained_model_revision", revision, frozen_model["revision"])
    if not isinstance(revision, str) or not EXACT_REVISION.fullmatch(revision):
        errors.append("model.pretrained_model_revision must be an exact 40-character commit hash")

    for key, expected in frozen_model["training"].items():
        _expect(errors, f"training.{key}", config.get("training", {}).get(key), expected)
    for section in ("lora", "distillation"):
        for key, expected in frozen_model.get(section, {}).items():
            _expect(errors, f"{section}.{key}", config.get(section, {}).get(key), expected)
    return errors


def validate_cloud_preflight(
    protocol_path: str | Path,
    config_paths: list[str | Path],
    job_path: str | Path,
) -> dict[str, Any]:
    protocol_path = Path(protocol_path)
    protocol = load_yaml(protocol_path)
    errors: list[str] = []
    if protocol.get("status") != "frozen_for_training":
        errors.append("protocol.status must be frozen_for_training")
    for field in (protocol["dataset"]["revision"], protocol["dataset"]["source_revision"]):
        if not isinstance(field, str) or not EXACT_REVISION.fullmatch(field):
            errors.append(f"dataset revision is not an exact commit hash: {field!r}")

    seen: set[str] = set()
    configs: dict[str, dict[str, Any]] = {}
    for raw_path in config_paths:
        path = Path(raw_path)
        config = load_yaml(path)
        experiment_type = str(config.get("experiment", {}).get("type", ""))
        seen.add(experiment_type)
        configs[experiment_type] = config
        errors.extend(f"{path}: {item}" for item in validate_experiment_config(config, protocol))
    missing = sorted(set(REQUIRED_EXPERIMENTS) - seen)
    if missing:
        errors.append(f"missing frozen experiment configs: {missing}")

    if "student" in configs and "student_kd" in configs:
        for section in ("model", "training"):
            if configs["student"].get(section) != configs["student_kd"].get(section):
                errors.append(f"plain and distilled student {section} sections must be identical")

    with Path(job_path).open("r", encoding="utf-8") as file:
        job = yaml.safe_load(file) or {}
    _expect(
        errors,
        "job.cloud-instance-types",
        job.get("cloud-instance-types"),
        [protocol["cloud"]["instance_type"]],
    )
    allowed_commands = {
        "python scripts/run_t4_stages.py",
        "python scripts/run_t4_recovery.py --resume-archive ${RESUME_ARCHIVE}",
    }
    if job.get("cmd") not in allowed_commands:
        errors.append("cloud job must execute an approved budget-guarded stage runner")
    if "run_t4_recovery.py" in str(job.get("cmd", "")):
        resume_inputs = [
            item
            for item in job.get("inputs", [])
            if isinstance(item, dict)
            and item.get("artifacts/reliability_t4_resume.tar.gz") == "RESUME_ARCHIVE"
        ]
        if not resume_inputs:
            errors.append(
                "recovery job must stage the prior artifact archive as RESUME_ARCHIVE"
            )
    outputs = job.get("outputs", [])
    if not any(
        isinstance(output, str)
        and output.startswith("artifacts/reliability_t4")
        and output.endswith(".tar.gz")
        for output in outputs
    ):
        errors.append("cloud job must export the reliability artifact archive")
    requirements_path = Path(job.get("env", {}).get("python", {}).get("requirements-file", ""))
    if not requirements_path.is_file():
        errors.append(f"cloud requirements file is missing: {requirements_path}")
    else:
        requirements = [
            line.strip()
            for line in requirements_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        mutable = [line for line in requirements if "==" not in line]
        if mutable:
            errors.append(f"cloud requirements must use exact versions: {mutable}")
        required_packages = {"torch", "transformers", "peft", "numpy", "pandas", "pyarrow"}
        installed = {line.split("==", 1)[0].lower() for line in requirements}
        missing_packages = sorted(required_packages - installed)
        if missing_packages:
            errors.append(f"cloud requirements are missing packages: {missing_packages}")

    if errors:
        raise ValueError("Cloud training preflight failed:\n- " + "\n- ".join(errors))
    return {
        "status": "passed",
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_hash(protocol),
        "protocol_path": str(protocol_path),
        "experiment_types": list(REQUIRED_EXPERIMENTS),
        "test_evaluation_enabled": False,
        "instance_type": protocol["cloud"]["instance_type"],
        "budget_rub": protocol["cloud"]["max_budget_rub"],
    }


def _expect(errors: list[str], field: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        errors.append(f"{field}={actual!r}, expected {expected!r}")
