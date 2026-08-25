from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest
import yaml

from scripts.run_t4_recovery import _restore_archive


def test_recovery_job_passes_staged_archive_to_runner() -> None:
    job = yaml.safe_load(Path("jobs/resume_t4.yaml").read_text(encoding="utf-8"))

    assert job["cmd"].endswith("--resume-archive ${RESUME_ARCHIVE}")
    assert {
        "artifacts/reliability_t4_artifacts.tar.gz": "RESUME_ARCHIVE"
    } in job["inputs"]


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
