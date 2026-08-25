from __future__ import annotations

import os
import signal
import tarfile
from pathlib import Path

import torch

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.data.load import download_banking77_train_only  # noqa: E402
from banknlp.experiments.runner import run_experiment  # noqa: E402

SMOKE_TIMEOUT_SECONDS = 30 * 60


def _raise_timeout(_signum: int, _frame: object) -> None:
    raise TimeoutError(f"Cloud smoke exceeded {SMOKE_TIMEOUT_SECONDS} seconds")


def _install_timeout() -> None:
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.alarm(SMOKE_TIMEOUT_SECONDS)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for cloud smoke acceptance")
    if not Path("data/processed/train.parquet").exists():
        download_banking77_train_only("data/processed")
    run_experiment(
        "configs/reliability/cloud_smoke.yaml",
        smoke=False,
        allow_test=False,
        resume=False,
    )


def _archive_smoke() -> None:
    target = Path(
        os.environ.get(
            "ARTIFACTS",
            "artifacts/cloud_smoke_artifacts.tar.gz",
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for candidate in ("artifacts/experiments.csv", "artifacts/runs"):
            path = Path(candidate)
            if path.exists():
                archive.add(path, arcname=path.relative_to("artifacts"))
    print(f"cloud_smoke_artifact={target} size_bytes={target.stat().st_size}")


if __name__ == "__main__":
    _install_timeout()
    try:
        main()
    finally:
        _archive_smoke()
