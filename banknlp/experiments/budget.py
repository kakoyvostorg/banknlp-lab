from __future__ import annotations

import csv
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from banknlp.config import ensure_dir

INSTANCE_RATES_RUB_PER_HOUR = {"gt4.1": 168.48, "gt4i.1": 234.0}


@dataclass(frozen=True)
class BudgetGuard:
    instance_type: str = "gt4.1"
    budget_rub: float = 1000.0
    hard_runtime_hours: float = 5.0

    @property
    def hourly_rate(self) -> float:
        try:
            return INSTANCE_RATES_RUB_PER_HOUR[self.instance_type]
        except KeyError as exc:
            raise ValueError(f"Unapproved instance type: {self.instance_type}") from exc

    def projected_cost(self, elapsed_seconds: float, remaining_seconds: float = 0.0) -> float:
        return (elapsed_seconds + remaining_seconds) / 3600.0 * self.hourly_rate

    def may_start(self, elapsed_seconds: float, forecast_seconds: float, *, optional: bool) -> bool:
        projected_hours = (elapsed_seconds + forecast_seconds) / 3600.0
        if optional and elapsed_seconds >= 4 * 3600 + 20 * 60:
            return False
        return (
            projected_hours <= self.hard_runtime_hours
            and self.projected_cost(elapsed_seconds, forecast_seconds) <= self.budget_rub
        )

    def save_only(self, elapsed_seconds: float) -> bool:
        return elapsed_seconds >= 4 * 3600 + 40 * 60


def append_cost_ledger(path: str | Path, event: dict[str, Any]) -> None:
    target = Path(path)
    fields = [
        "timestamp",
        "run_id",
        "stage",
        "instance_type",
        "elapsed_seconds",
        "job_elapsed_seconds",
        "rate_rub_per_hour",
        "estimated_cost_rub",
        "cumulative_estimated_cost_rub",
        "status",
    ]
    row = {field: str(event.get(field, "")) for field in fields}
    row["timestamp"] = row["timestamp"] or datetime.now(UTC).isoformat()
    rows = []
    if target.exists():
        with target.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
    rows.append(row)
    rows = [{field: str(item.get(field, "")) for field in fields} for item in rows]
    ensure_dir(target.parent)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, target)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
