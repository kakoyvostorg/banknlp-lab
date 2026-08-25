from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import load_yaml, write_json  # noqa: E402
from banknlp.experiments.protocol import protocol_hash  # noqa: E402
from banknlp.experiments.registry import ExperimentRegistry  # noqa: E402
from scripts.run_t4_recovery import (  # noqa: E402
    _find_verified_completed_result,
    _restore_archive,
)
from scripts.run_t4_stages import (  # noqa: E402
    _materialize_kd_config,
    _materialize_seed_config,
)


def main(archive: Path, output: Path) -> dict:
    if not archive.is_file():
        raise FileNotFoundError(f"Recovery archive does not exist: {archive}")
    expected_protocol_hash = protocol_hash(load_yaml("configs/reliability/protocol.yaml"))
    with tempfile.TemporaryDirectory(prefix="banknlp-recovery-preflight-") as directory:
        artifact_root = Path(directory) / "artifacts"
        _restore_archive(archive, artifact_root)
        registry = ExperimentRegistry(artifact_root)
        results: dict[str, dict] = {}

        for stage, config_path in (
            ("teacher", Path("configs/reliability/teacher.yaml")),
            ("lora", Path("configs/reliability/lora_r8.yaml")),
            ("student", Path("configs/reliability/student.yaml")),
        ):
            results[stage] = _check_stage(
                registry, stage, config_path, expected_protocol_hash
            )

        teacher_result = results["teacher"].get("result")
        if teacher_result:
            teacher_logits = Path(teacher_result["artifact_dir"]) / "train_logits.npz"
            kd_config = _materialize_kd_config(teacher_logits)
            results["student_kd"] = _check_stage(
                registry, "student_kd", kd_config, expected_protocol_hash
            )
            for stage, source, logits in (
                ("student_seed43", Path("configs/reliability/student.yaml"), None),
                (
                    "student_kd_seed43",
                    Path("configs/reliability/student_kd.yaml"),
                    teacher_logits,
                ),
            ):
                runtime = _materialize_seed_config(source, 43, logits)
                results[stage] = _check_stage(
                    registry, stage, runtime, expected_protocol_hash
                )

        required = ("teacher", "lora", "student", "student_kd")
        missing_required = [
            stage for stage in required if not results.get(stage, {}).get("reusable")
        ]
        report = {
            "status": "passed" if not missing_required else "failed",
            "archive": str(archive),
            "archive_sha256": _sha256(archive),
            "protocol_sha256": expected_protocol_hash,
            "artifact_checksums_verified": True,
            "partition_example_ids_verified": True,
            "local_parquet_file_hash_verified": False,
            "cloud_recovery_will_verify_parquet_file_hash": True,
            "missing_required": missing_required,
            "stages": {
                stage: {
                    key: value
                    for key, value in payload.items()
                    if key != "result"
                }
                for stage, payload in results.items()
            },
        }
        write_json(output, report)
        if missing_required:
            raise RuntimeError(
                f"Recovery archive is missing valid required stages: {missing_required}"
            )
        return report


def _check_stage(
    registry: ExperimentRegistry,
    stage: str,
    config_path: Path,
    expected_protocol_hash: str,
) -> dict:
    result, invalid = _find_verified_completed_result(
        registry,
        stage,
        config_path,
        expected_protocol_hash,
        verify_train_file_hash=False,
    )
    return {
        "reusable": result is not None,
        "action": "reuse" if result is not None else "run",
        "run_id": result.get("run_id") if result else None,
        "invalid_completed_runs": [
            {"run_id": row["run_id"], "reason": reason} for row, reason in invalid
        ],
        "result": result,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify a partial T4 archive before submitting a paid recovery job."
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/recovery_archive_preflight.json"),
    )
    arguments = parser.parse_args()
    payload = main(arguments.archive, arguments.output)
    print(
        f"recovery_archive_preflight={payload['status']} "
        f"sha256={payload['archive_sha256']}"
    )
