from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest
import yaml

from scripts.run_t4_recovery import _restore_archive
from scripts.run_t4_stages import _materialize_seed_config
from scripts.run_t4_tuning import _materialize_tuning_config, validate_tuning_inputs


def test_recovery_job_passes_staged_archive_to_runner() -> None:
    job = yaml.safe_load(Path("jobs/resume_t4.yaml").read_text(encoding="utf-8"))

    assert job["cmd"].endswith("--resume-archive ${RESUME_ARCHIVE}")
    assert {
        "artifacts/reliability_t4_resume.tar.gz": "RESUME_ARCHIVE"
    } in job["inputs"]


def test_t4_cli_dependencies_are_compatible() -> None:
    requirements = Path("jobs/t4_requirements.txt").read_text(encoding="utf-8").splitlines()

    assert "typer==0.12.5" in requirements
    assert "click==8.1.7" in requirements


def test_tuning_job_is_validation_only_and_budget_guarded() -> None:
    report = validate_tuning_inputs()

    assert report["status"] == "passed"
    assert report["test_evaluation_enabled"] is False
    assert report["budget_rub"] == 150.0


def test_tuning_config_changes_epochs_without_opening_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "student.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "experiment": {"name": "student", "type": "student"},
                "training": {"epochs": 15},
                "evaluation": {"evaluate_test": False},
                "tracking": {"protocol_path": "old.yaml"},
            }
        ),
        encoding="utf-8",
    )

    path = _materialize_tuning_config(source, name="student_e25", seed=43, epochs=25)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert config["seed"] == 43
    assert config["training"]["epochs"] == 25
    assert config["evaluation"]["evaluate_test"] is False
    assert config["tracking"]["protocol_path"].endswith("tuning_protocol.yaml")


def test_repeated_training_seed_preserves_frozen_split_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "student.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "experiment": {"name": "student", "type": "student"},
                "data": {"split_seed": 42},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    runtime = _materialize_seed_config(source, 43, None)
    config = yaml.safe_load(runtime.read_text(encoding="utf-8"))

    assert config["seed"] == 43
    assert config["data"]["split_seed"] == 42


def test_restore_archive_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        payload = b"unsafe"
        member = tarfile.TarInfo("../outside.txt")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    with pytest.raises(ValueError, match="Unsafe resume archive member"):
        _restore_archive(archive_path, tmp_path / "artifacts")

    assert not (tmp_path / "outside.txt").exists()


def test_restore_archive_extracts_expected_relative_files(tmp_path: Path) -> None:
    archive_path = tmp_path / "safe.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        payload = b"run_id,status\nfixture,completed\n"
        member = tarfile.TarInfo("experiments.csv")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    target = tmp_path / "artifacts"
    _restore_archive(archive_path, target)

    assert (target / "experiments.csv").read_bytes() == payload
