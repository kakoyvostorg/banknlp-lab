from __future__ import annotations

from pathlib import Path

from banknlp.experiments.registry import ExperimentRegistry


def test_registry_is_atomic_and_resume_skips_completed_run(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "artifacts")
    config = {"seed": 42, "experiment": {"type": "student"}}
    row, skipped = registry.start(
        config,
        model_name="student",
        seed=42,
        dataset_revision="fixture",
        device="cpu",
        precision="float32",
        model_revision="a" * 40,
        protocol_sha256="b" * 64,
        source_tree_revision="c" * 64,
    )
    assert skipped is False
    manifest = registry.annotate_manifest(row["run_id"], test_loaded=False)
    assert manifest["model_revision"] == "a" * 40
    assert manifest["protocol_sha256"] == "b" * 64
    assert manifest["source_tree_sha256"] == "c" * 64
    registry.finish(row["run_id"])

    resumed, skipped = registry.start(
        config,
        model_name="student",
        seed=42,
        dataset_revision="fixture",
        device="cpu",
        precision="float32",
    )
    assert skipped is True
    assert resumed["run_id"] == row["run_id"]


def test_registry_can_invalidate_protocol_incompatible_run(tmp_path: Path) -> None:
    registry = ExperimentRegistry(tmp_path / "artifacts")
    config = {"seed": 43, "experiment": {"type": "student"}}
    row, _ = registry.start(
        config,
        model_name="student_seed43",
        seed=43,
        dataset_revision="fixture",
        device="cpu",
        precision="float32",
    )
    registry.finish(row["run_id"], status="completed")

    invalid = registry.invalidate(row["run_id"], reason="wrong split seed")

    assert invalid["status"] == "invalid"
    assert registry.find_completed(row["config_hash"]) is None
