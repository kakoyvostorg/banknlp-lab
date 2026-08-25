from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from banknlp.config import ensure_dir, read_json
from banknlp.experiments.registry import ExperimentRegistry

COMPARISON_COLUMNS = [
    "model",
    "seed",
    "evaluation_split",
    "total_params",
    "trainable_params",
    "train_time_min",
    "peak_vram_mb",
    "checkpoint_mb",
    "accuracy",
    "macro_f1",
    "critical_recall",
    "top3_accuracy",
    "nll_raw",
    "nll_calibrated",
    "ece_raw",
    "ece_calibrated",
    "aurc",
    "ood_auroc",
    "p95_latency_batch1_ms",
    "throughput_batch32",
]


def build_report(
    registry_path: str | Path = "artifacts/experiments.csv",
    output_dir: str | Path = "report",
) -> dict[str, Any]:
    registry_path = Path(registry_path)
    output = ensure_dir(output_dir)
    tables = ensure_dir(output / "tables")
    figures = ensure_dir(output / "figures")
    registry = ExperimentRegistry(registry_path.parent)
    comparison_rows = []
    failed_rows = []
    smoke_rows = []
    research_artifacts: list[tuple[str, Path]] = []
    for row in registry.read_rows():
        if row["status"] != "completed":
            failed_rows.append(row)
            continue
        artifact_dir = Path(row["artifact_dir"])
        metadata = _optional_json(artifact_dir / "model_metadata.json")
        if metadata.get("exclude_from_research_results") or metadata.get("smoke_backend"):
            smoke_rows.append(row)
            continue
        comparison_rows.append(_comparison_row(row, artifact_dir, metadata))
        research_artifacts.append((row["model_name"], artifact_dir))

    comparison = pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)
    comparison.to_csv(tables / "model_comparison.csv", index=False)
    pd.DataFrame(failed_rows).to_csv(tables / "failed_runs.csv", index=False)
    pd.DataFrame(smoke_rows).to_csv(tables / "smoke_runs.csv", index=False)
    _build_figures(comparison, figures, research_artifacts)
    readme = _render_report(comparison, failed_rows, smoke_rows)
    (output / "README.md").write_text(readme, encoding="utf-8")
    return {
        "output_dir": str(output),
        "research_runs": len(comparison_rows),
        "smoke_runs_excluded": len(smoke_rows),
        "failed_runs": len(failed_rows),
    }


def _comparison_row(
    registry_row: dict[str, str], artifact_dir: Path, metadata: dict[str, Any]
) -> dict[str, Any]:
    metrics = _optional_json(artifact_dir / "metrics.json")
    reliability = _optional_json(artifact_dir / "reliability_metrics.json")
    benchmark = _optional_json(artifact_dir / "benchmark.json")
    split = (
        "test"
        if isinstance(metrics.get("test"), dict) and "accuracy" in metrics["test"]
        else "validation"
    )
    quality = metrics.get(split, {})
    reliability_split = reliability.get(split, reliability.get("validation", {}))
    calibration = reliability_split.get("calibration", {})
    raw = calibration.get("raw", {})
    calibrated = calibration.get("calibrated", {})
    ood = reliability.get("ood", {}).get("calibrated", {})
    ood_auroc = max((float(value.get("auroc", 0.0)) for value in ood.values()), default=None)
    batch1 = _benchmark_value(benchmark, 1, "p95_latency_ms")
    batch32 = _benchmark_value(benchmark, 32, "samples_per_second")
    checkpoint_mb = benchmark.get("checkpoint_mb")
    return {
        "model": registry_row["model_name"],
        "seed": registry_row["seed"],
        "evaluation_split": split,
        "total_params": metadata.get("total_parameters"),
        "trainable_params": metadata.get("trainable_parameters"),
        "train_time_min": _divide(metrics.get("train_time_seconds"), 60.0),
        "peak_vram_mb": metrics.get("peak_vram_mb"),
        "checkpoint_mb": checkpoint_mb,
        "accuracy": quality.get("accuracy"),
        "macro_f1": quality.get("macro_f1"),
        "critical_recall": quality.get("business", {}).get("critical_recall"),
        "top3_accuracy": quality.get("top_3_accuracy"),
        "nll_raw": raw.get("nll"),
        "nll_calibrated": calibrated.get("nll"),
        "ece_raw": raw.get("ece"),
        "ece_calibrated": calibrated.get("ece"),
        "aurc": reliability_split.get("aurc"),
        "ood_auroc": ood_auroc,
        "p95_latency_batch1_ms": batch1,
        "throughput_batch32": batch32,
    }


def _build_figures(
    comparison: pd.DataFrame,
    output: Path,
    research_artifacts: list[tuple[str, Path]],
) -> None:
    if comparison.empty and not research_artifacts:
        return
    import matplotlib.pyplot as plt

    if not comparison.empty:
        plots = (
            (
                "trainable_params",
                "accuracy",
                "Trainable parameters",
                "Accuracy",
                "quality_vs_params.png",
            ),
            (
                "p95_latency_batch1_ms",
                "accuracy",
                "p95 latency, batch 1 (ms)",
                "Accuracy",
                "quality_vs_latency.png",
            ),
        )
        for x, y, xlabel, ylabel, filename in plots:
            valid = comparison.dropna(subset=[x, y])
            if valid.empty:
                continue
            figure, axis = plt.subplots(figsize=(7, 4.5))
            axis.scatter(valid[x], valid[y])
            for _, row in valid.iterrows():
                axis.annotate(str(row["model"]), (row[x], row[y]))
            axis.set(xlabel=xlabel, ylabel=ylabel)
            axis.grid(alpha=0.25)
            figure.tight_layout()
            figure.savefig(output / filename, dpi=160)
            plt.close(figure)

    student_curves = []
    for model_name, artifact_dir in research_artifacts:
        safe_name = model_name.replace("/", "_")
        reliability_path = artifact_dir / "reliability_bins.csv"
        if reliability_path.exists():
            bins = pd.read_csv(reliability_path)
            figure, axis = plt.subplots(figsize=(6, 5))
            for state, group in bins.groupby("state"):
                axis.plot(group["mean_confidence"], group["accuracy"], marker="o", label=state)
            axis.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.5)
            axis.set(xlabel="Mean confidence", ylabel="Accuracy", title=model_name)
            axis.legend()
            figure.tight_layout()
            figure.savefig(output / f"{safe_name}_reliability.png", dpi=160)
            plt.close(figure)
        risk_path = artifact_dir / "risk_coverage.csv"
        if risk_path.exists():
            risk = pd.read_csv(risk_path).sort_values("coverage")
            figure, axis = plt.subplots(figsize=(6, 4.5))
            axis.plot(risk["coverage"], risk["selective_risk"])
            axis.set(xlabel="Coverage", ylabel="Selective risk", title=model_name)
            axis.grid(alpha=0.25)
            figure.tight_layout()
            figure.savefig(output / f"{safe_name}_risk_coverage.png", dpi=160)
            plt.close(figure)
        training_path = artifact_dir / "training_log.csv"
        if "student" in model_name and training_path.exists():
            training = pd.read_csv(training_path)
            if {"epoch", "val_macro_f1"} <= set(training.columns):
                student_curves.append((model_name, training))
        robustness = _optional_json(artifact_dir / "robustness_metrics.json")
        by_transform = robustness.get("by_transformation", {})
        if by_transform:
            names = list(by_transform)
            degradation = [by_transform[name]["absolute_degradation"] for name in names]
            figure, axis = plt.subplots(figsize=(7, 4.5))
            axis.bar(names, degradation)
            axis.set(ylabel="Absolute accuracy degradation", title=model_name)
            axis.tick_params(axis="x", rotation=25)
            figure.tight_layout()
            figure.savefig(output / f"{safe_name}_robustness.png", dpi=160)
            plt.close(figure)
    if student_curves:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        for model_name, training in student_curves:
            axis.plot(training["epoch"], training["val_macro_f1"], marker="o", label=model_name)
        axis.set(xlabel="Epoch", ylabel="Validation macro-F1", title="Student training curves")
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / "student_training_curves.png", dpi=160)
        plt.close(figure)


def _render_report(
    comparison: pd.DataFrame, failed_rows: list[dict[str, str]], smoke_rows: list[dict[str, str]]
) -> str:
    if comparison.empty:
        table = "No non-smoke research runs are registered yet."
    else:
        table = comparison.to_markdown(index=False)
    return f"""# BankNLP Reliability Lab Report

This report is generated exclusively from the experiment registry and saved machine-readable artifacts. Synthetic smoke runs are excluded from research comparisons.

## 1. Problem and motivation

Compare full fine-tuning, LoRA, a small student, and the same student with logit distillation while measuring calibration, selective routing, OOD behavior, robustness, and efficiency.

## 2. Experimental protocol

Model selection, temperature fitting, and selective thresholds use validation data only. Final test access is recorded in `artifacts/test_access_log.jsonl`.

## 3–8. Model, reliability, and efficiency results

{table}

## 9. Limitations

- Registered non-smoke runs: {len(comparison)}.
- Synthetic smoke runs excluded: {len(smoke_rows)}.
- Failed, interrupted, or protocol-invalid runs retained: {len(failed_rows)}.
- Single-seed results must be interpreted as pilots unless a repeated seed is present.
- Synthetic text perturbations are not a substitute for production or real OOD traffic.

## 10. Conclusions

Conclusions are intentionally left result-dependent. Rebuild this report after completed runs; do not insert untracked numbers manually.
"""


def _optional_json(path: Path) -> dict[str, Any]:
    return read_json(path) if path.exists() else {}


def _divide(value: Any, denominator: float) -> float | None:
    return float(value) / denominator if value is not None else None


def _benchmark_value(payload: dict[str, Any], batch_size: int, field: str) -> Any:
    for row in payload.get("rows", []):
        if int(row.get("batch_size", -1)) == batch_size:
            return row.get("end_to_end", {}).get(field)
    return None
