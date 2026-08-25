from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from banknlp.config import ensure_dir, read_json, write_json

REGISTRY_FIELDS = [
    "run_id",
    "git_commit",
    "timestamp",
    "model_name",
    "model_revision",
    "config_hash",
    "protocol_sha256",
    "source_tree_sha256",
    "seed",
    "dataset_revision",
    "device",
    "precision",
    "start_time",
    "end_time",
    "status",
    "artifact_dir",
    "error",
]


def canonical_config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def resolved_dataset_revision(config: dict[str, Any]) -> str:
    """Prefer exact prepared-file hashes over a mutable dataset alias."""
    data_config = config.get("data", {})
    configured = str(data_config.get("dataset_revision", "PolyAI/banking77"))
    labels_path = data_config.get("labels_path")
    if not labels_path:
        return configured
    report_path = Path(labels_path).with_name("dataset_report.json")
    if not report_path.exists():
        return configured
    report = read_json(report_path)
    artifacts = report.get("artifacts", {})
    train_hash = artifacts.get("train_sha256")
    test_hash = artifacts.get("test_sha256")
    if train_hash and test_hash:
        return f"{configured}:train={train_hash}:test={test_hash}"
    if train_hash:
        return f"{configured}:train={train_hash}"
    return configured


def source_tree_sha256(root: str | Path = ".") -> str:
    """Hash the exact lightweight source/config tree sent to a cloud job."""
    root_path = Path(root).resolve()
    candidates: list[Path] = []
    for relative in ("banknlp", "scripts", "configs", "jobs", "pyproject.toml", "Dockerfile"):
        path = root_path / relative
        if path.is_file():
            candidates.append(path)
        elif path.is_dir():
            candidates.extend(
                item
                for item in path.rglob("*")
                if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc"
            )
    digest = hashlib.sha256()
    for path in sorted(candidates):
        relative = path.relative_to(root_path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass
class ExperimentRegistry:
    artifact_root: Path = Path("artifacts")

    def __post_init__(self) -> None:
        self.artifact_root = Path(self.artifact_root)
        ensure_dir(self.artifact_root / "runs")

    @property
    def registry_path(self) -> Path:
        return self.artifact_root / "experiments.csv"

    @property
    def test_access_log_path(self) -> Path:
        return self.artifact_root / "test_access_log.jsonl"

    def find_completed(self, config_hash: str) -> dict[str, str] | None:
        matches = [
            row
            for row in self.read_rows()
            if row["config_hash"] == config_hash and row["status"] == "completed"
        ]
        return matches[-1] if matches else None

    def start(
        self,
        config: dict[str, Any],
        *,
        model_name: str,
        seed: int,
        dataset_revision: str,
        device: str,
        precision: str,
        model_revision: str = "",
        protocol_sha256: str = "",
        source_tree_revision: str = "",
        resume: bool = True,
    ) -> tuple[dict[str, str], bool]:
        config_hash = canonical_config_hash(config)
        completed = self.find_completed(config_hash) if resume else None
        if completed is not None:
            return completed, True

        started = utc_now()
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{model_name}-{config_hash[:8]}"
        artifact_dir = ensure_dir(self.artifact_root / "runs" / run_id)
        with (artifact_dir / "config.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)
        row = {
            "run_id": run_id,
            "git_commit": current_git_commit(),
            "timestamp": started,
            "model_name": model_name,
            "model_revision": model_revision,
            "config_hash": config_hash,
            "protocol_sha256": protocol_sha256,
            "source_tree_sha256": source_tree_revision,
            "seed": str(seed),
            "dataset_revision": dataset_revision,
            "device": device,
            "precision": precision,
            "start_time": started,
            "end_time": "",
            "status": "running",
            "artifact_dir": str(artifact_dir),
            "error": "",
        }
        write_json(artifact_dir / "manifest.json", row)
        self._upsert(row)
        return row, False

    def finish(self, run_id: str, *, status: str = "completed", error: str = "") -> dict[str, str]:
        if status not in {"completed", "failed", "interrupted"}:
            raise ValueError(f"Unsupported terminal status: {status}")
        rows = self.read_rows()
        try:
            row = next(item for item in rows if item["run_id"] == run_id)
        except StopIteration as exc:
            raise KeyError(f"Unknown run_id: {run_id}") from exc
        row.update({"status": status, "end_time": utc_now(), "error": error})
        self._upsert(row)
        manifest_path = Path(row["artifact_dir"]) / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        manifest.update(row)
        write_json(manifest_path, manifest)
        return row

    def invalidate(self, run_id: str, *, reason: str) -> dict[str, str]:
        """Exclude a completed run whose experimental protocol was later found invalid."""
        rows = self.read_rows()
        try:
            row = next(item for item in rows if item["run_id"] == run_id)
        except StopIteration as exc:
            raise KeyError(f"Unknown run_id: {run_id}") from exc
        row.update({"status": "invalid", "error": reason})
        self._upsert(row)
        artifact_dir = self.artifact_root / "runs" / run_id
        manifest_path = artifact_dir / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        manifest.update(row)
        write_json(manifest_path, manifest)
        return row

    def annotate_manifest(self, run_id: str, **metadata: Any) -> dict[str, Any]:
        rows = self.read_rows()
        matching = [row for row in rows if row["run_id"] == run_id]
        if not matching:
            raise KeyError(f"Unknown run_id: {run_id}")
        manifest_path = Path(matching[-1]["artifact_dir"]) / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else dict(matching[-1])
        manifest.update(metadata)
        write_json(manifest_path, manifest)
        return manifest

    def record_test_access(self, run_id: str, reason: str) -> dict[str, str]:
        rows = self.read_rows()
        matching = [row for row in rows if row["run_id"] == run_id]
        if not matching:
            raise KeyError(f"Unknown run_id: {run_id}")
        event = {
            "timestamp": utc_now(),
            "git_commit": current_git_commit(),
            "run_id": run_id,
            "reason": reason,
        }
        ensure_dir(self.test_access_log_path.parent)
        with self.test_access_log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        return event

    def read_rows(self) -> list[dict[str, str]]:
        if not self.registry_path.exists():
            return []
        with self.registry_path.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def _upsert(self, row: dict[str, Any]) -> None:
        normalized = {field: str(row.get(field, "")) for field in REGISTRY_FIELDS}
        rows = self.read_rows()
        rows = [item for item in rows if item["run_id"] != normalized["run_id"]]
        rows.append(normalized)
        rows = [
            {field: str(item.get(field, "")) for field in REGISTRY_FIELDS} for item in rows
        ]
        ensure_dir(self.registry_path.parent)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.registry_path.name}.", dir=self.registry_path.parent, text=True
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=REGISTRY_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_name, self.registry_path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
