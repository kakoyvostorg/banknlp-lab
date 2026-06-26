from __future__ import annotations

from pathlib import Path
from typing import Any

from banknlp.config import read_json
from banknlp.monitoring.drift import intent_distribution_drift
from banknlp.monitoring.logging import RequestLogger


def build_monitoring_report(
    request_logger: RequestLogger,
    train_distribution_path: str | Path | None = None,
) -> dict[str, Any]:
    summary = request_logger.summarize()
    report: dict[str, Any] = {"summary": summary}
    if train_distribution_path and Path(train_distribution_path).exists():
        dataset_report = read_json(train_distribution_path)
        train_distribution = dataset_report.get("train_label_distribution", {})
        report["drift"] = intent_distribution_drift(
            train_distribution=train_distribution,
            inference_distribution=summary.get("intent_distribution", {}),
        )
    return report
