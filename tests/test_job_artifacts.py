from __future__ import annotations

import tarfile
from pathlib import Path

from scripts.run_cloud_smoke import _archive_smoke
from scripts.run_t4_stages import _archive_artifacts


def test_cloud_smoke_archive_uses_datasphere_output_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    experiments = tmp_path / "artifacts" / "experiments.csv"
    experiments.parent.mkdir(parents=True)
    experiments.write_text("run_id,status\nsmoke,completed\n", encoding="utf-8")
    target = tmp_path / "datasphere-outputs" / "cloud-smoke.tar.gz"
    monkeypatch.setenv("ARTIFACTS", str(target))

    _archive_smoke()

    assert target.is_file()
    with tarfile.open(target, "r:gz") as archive:
        assert archive.getnames() == ["experiments.csv"]


def test_t4_archive_contains_registry_costs_preflight_and_frozen_inputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    (artifacts / "frozen_inputs").mkdir(parents=True)
    (artifacts / "runs" / "run-1").mkdir(parents=True)
    (artifacts / "experiments.csv").write_text("run_id,status\nrun-1,completed\n")
    (artifacts / "cost_ledger.csv").write_text("run_id,status\nrun-1,completed\n")
    (artifacts / "cloud_preflight.json").write_text('{"status":"passed"}\n')
    (artifacts / "frozen_inputs" / "protocol.yaml").write_text("status: frozen\n")
    (artifacts / "runs" / "run-1" / "manifest.json").write_text(
        '{"status":"completed"}\n'
    )
    target = tmp_path / "datasphere-outputs" / "reliability.tar.gz"

    _archive_artifacts(target)

    with tarfile.open(target, "r:gz") as archive:
        names = set(archive.getnames())
    assert "experiments.csv" in names
    assert "cost_ledger.csv" in names
    assert "cloud_preflight.json" in names
    assert "frozen_inputs/protocol.yaml" in names
    assert "runs/run-1/manifest.json" in names
