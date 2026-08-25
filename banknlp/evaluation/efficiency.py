from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch


def parameter_counts(model: torch.nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "trainable_percentage": 100.0 * trainable / total if total else 0.0,
    }


def checkpoint_size_mb(path: str | Path) -> float:
    root = Path(path)
    files = [root] if root.is_file() else [item for item in root.rglob("*") if item.is_file()]
    return sum(item.stat().st_size for item in files) / (1024**2)


def benchmark_callable(
    function: Callable[[], Any],
    *,
    batch_size: int,
    warmup_iterations: int = 30,
    measured_iterations: int = 200,
    synchronize: Callable[[], None] | None = None,
) -> dict[str, float | int]:
    for _ in range(warmup_iterations):
        function()
    latencies = []
    started_all = time.perf_counter()
    for _ in range(measured_iterations):
        if synchronize:
            synchronize()
        started = time.perf_counter()
        function()
        if synchronize:
            synchronize()
        latencies.append((time.perf_counter() - started) * 1000.0)
    elapsed = time.perf_counter() - started_all
    array = np.asarray(latencies)
    return {
        "batch_size": int(batch_size),
        "warmup_iterations": int(warmup_iterations),
        "measured_iterations": int(measured_iterations),
        "p50_latency_ms": float(np.percentile(array, 50)),
        "p95_latency_ms": float(np.percentile(array, 95)),
        "p99_latency_ms": float(np.percentile(array, 99)),
        "samples_per_second": float(batch_size * measured_iterations / elapsed),
    }
