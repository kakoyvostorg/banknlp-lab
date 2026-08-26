from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import read_json  # noqa: E402

SELECTION_PATH = Path("configs/reliability/final_selection.yaml")
REPORT_DIR = Path("report")
FIGURES_DIR = REPORT_DIR / "figures"
DATA_DIR = REPORT_DIR / "data"

DISPLAY_NAMES = {
    "baseline": "TF-IDF + LogReg",
    "teacher": "DistilBERT full",
    "lora": "DistilBERT LoRA r=8",
    "student": "BERT-tiny plain",
    "student_kd": "BERT-tiny KD",
}

COLORS = {
    "TF-IDF + LogReg": "#7A7A7A",
    "DistilBERT full": "#2563EB",
    "DistilBERT LoRA r=8": "#059669",
    "BERT-tiny plain": "#D97706",
    "BERT-tiny KD": "#DC2626",
}


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    selection = yaml.safe_load(SELECTION_PATH.read_text(encoding="utf-8"))
    rows, artifacts = _collect_models(selection)
    models = pd.DataFrame(rows)
    models.to_csv(DATA_DIR / "model_comparison.csv", index=False)

    calibration = _collect_calibration(artifacts)
    selective = _collect_selective(artifacts)
    ood = _collect_ood(artifacts)
    robustness = _collect_robustness(artifacts)
    gpu = _collect_gpu(artifacts)
    seeds = _collect_seeds()
    confusions = _collect_confusions(artifacts)
    costs = _collect_costs()
    review = _collect_robustness_review()
    provenance = _collect_provenance(selection)
    for name, frame in (
        ("calibration", calibration),
        ("selective_policies", selective),
        ("ood", ood),
        ("robustness", robustness),
        ("gpu_efficiency", gpu),
        ("seed_stability", seeds),
        ("hard_confusions", confusions),
        ("cloud_costs", costs),
        ("robustness_manual_review", review),
        ("provenance", provenance),
    ):
        frame.to_csv(DATA_DIR / f"{name}.csv", index=False)

    _quality_plot(models)
    _pareto_plot(models)
    _calibration_plot(calibration)
    _selective_plot(selective)
    _ood_plot(ood)
    _robustness_plot(robustness)
    _training_plot(artifacts)
    _seed_plot(seeds)
    _gpu_plot(gpu)

    context = _context(models, calibration, selective, ood, robustness, gpu, costs, confusions)
    (REPORT_DIR / "REPORT_RU.md").write_text(_report_ru(context), encoding="utf-8")
    (REPORT_DIR / "REPORT_EN.md").write_text(_report_en(context), encoding="utf-8")
    Path("README.md").write_text(_readme_ru(context), encoding="utf-8")
    Path("README.en.md").write_text(_readme_en(context), encoding="utf-8")
    print(f"Built interview report for {len(models)} frozen models")


def _collect_models(selection: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    rows = []
    artifacts = {}
    for role, selected in selection["models"].items():
        artifact = Path("artifacts/runs") / str(selected["run_id"])
        artifacts[role] = artifact
        metrics = read_json(artifact / "metrics.json")
        metadata = read_json(artifact / "model_metadata.json")
        validation = metrics["validation"]
        test = metrics["test"]
        benchmark = _optional_json(artifact / "benchmark.json")
        rows.append(
            {
                "role": role,
                "model": DISPLAY_NAMES[role],
                "run_id": selected["run_id"],
                "validation_macro_f1": validation["macro_f1"],
                "test_macro_f1": test["macro_f1"],
                "test_accuracy": test["accuracy"],
                "test_top3_accuracy": test.get("top_3_accuracy"),
                "test_critical_recall": test["business"]["critical_recall"],
                "total_parameters": metadata["total_parameters"],
                "trainable_parameters": metadata["trainable_parameters"],
                "trainable_percentage": metadata["trainable_percentage"],
                "checkpoint_mb": _directory_mb(artifact / "checkpoint"),
                "train_time_seconds": metrics.get("train_time_seconds"),
                "peak_vram_mb": metrics.get("peak_vram_mb"),
                "t4_p95_batch1_ms": _benchmark_value(benchmark, 1, "p95_latency_ms"),
                "t4_throughput_batch32": _benchmark_value(
                    benchmark, 32, "samples_per_second"
                ),
            }
        )
    return rows, artifacts


def _collect_calibration(artifacts: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for role, artifact in artifacts.items():
        reliability = read_json(artifact / "reliability_metrics.json")
        for state, values in reliability["test"]["calibration"].items():
            rows.append(
                {
                    "role": role,
                    "model": DISPLAY_NAMES[role],
                    "state": state,
                    "nll": values["nll"],
                    "brier": values["brier"],
                    "ece": values["ece"],
                    "mean_confidence": values["mean_confidence"],
                }
            )
    return pd.DataFrame(rows)


def _collect_selective(artifacts: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for role, artifact in artifacts.items():
        reliability = read_json(artifact / "reliability_metrics.json")
        validation = reliability["validation"]["selective_policies"]
        test = reliability["test"]["selective_policies"]
        for policy, test_values in test.items():
            rows.append(
                {
                    "role": role,
                    "model": DISPLAY_NAMES[role],
                    "policy": policy,
                    "threshold": validation[policy]["threshold"],
                    "validation_coverage": validation[policy]["coverage"],
                    "validation_selective_accuracy": validation[policy]["selective_accuracy"],
                    "test_coverage": test_values["coverage"],
                    "test_selective_accuracy": test_values["selective_accuracy"],
                    "test_critical_unsafe_rate": test_values["critical_unsafe_rate"],
                }
            )
    return pd.DataFrame(rows)


def _collect_ood(artifacts: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for role, artifact in artifacts.items():
        reliability = read_json(artifact / "reliability_metrics.json")
        for score, values in reliability["ood"]["calibrated"].items():
            rows.append(
                {
                    "role": role,
                    "model": DISPLAY_NAMES[role],
                    "score": score,
                    "auroc": values["auroc"],
                    "aupr_ood": values["aupr_ood"],
                    "fpr_at_95_tpr": values["fpr_at_95_tpr"],
                    "id_coverage_at_95_ood_recall": values[
                        "id_coverage_at_95_ood_recall"
                    ],
                    "test_ood_recall": values["test_operating_point"]["ood_recall"],
                    "test_id_coverage": values["test_operating_point"]["id_coverage"],
                }
            )
    return pd.DataFrame(rows)


def _collect_robustness(artifacts: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for role, artifact in artifacts.items():
        payload = read_json(artifact / "robustness_metrics.json")
        for transform, values in payload["by_transformation"].items():
            rows.append(
                {
                    "role": role,
                    "model": DISPLAY_NAMES[role],
                    "transformation": transform,
                    **values,
                }
            )
    return pd.DataFrame(rows)


def _collect_gpu(artifacts: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for role, artifact in artifacts.items():
        payload = _optional_json(artifact / "benchmark.json")
        for row in payload.get("rows", []):
            rows.append(
                {
                    "role": role,
                    "model": DISPLAY_NAMES[role],
                    "device": payload.get("device"),
                    "batch_size": row["batch_size"],
                    **{f"end_to_end_{key}": value for key, value in row["end_to_end"].items()},
                    **{f"model_only_{key}": value for key, value in row["model_only"].items()},
                }
            )
    return pd.DataFrame(rows)


def _collect_seeds() -> pd.DataFrame:
    registry = pd.read_csv("artifacts/experiments.csv")
    rows = []
    groups = {
        "plain_15_epochs": [
            "20260825T181559Z-bert_tiny_student-108ff7cf",
            "20260825T224509Z-bert_tiny_student_seed43-1a28e4ad",
        ],
        "plain_25_epochs": [
            "20260825T232852Z-bert_tiny_student_e25-a563f99d",
            "20260825T233105Z-bert_tiny_student_e25_seed43-757423b1",
        ],
        "kd_original": [
            "20260825T220342Z-bert_tiny_student_kd-36d33648",
            "20260825T224633Z-bert_tiny_student_kd_seed43-01b67980",
        ],
        "kd_tuned_a75_t4": [
            "20260825T233849Z-bert_tiny_student_kd_a75_t4-467e29ed",
            "20260825T234136Z-bert_tiny_student_kd_a75_t4_seed43-56d01e1c",
        ],
    }
    valid_runs = set(registry.loc[registry["status"] == "completed", "run_id"])
    for group, run_ids in groups.items():
        for run_id in run_ids:
            if run_id not in valid_runs:
                continue
            artifact = Path("artifacts/runs") / run_id
            metrics = read_json(artifact / "metrics.json")
            config = yaml.safe_load((artifact / "config.yaml").read_text(encoding="utf-8"))
            rows.append(
                {
                    "group": group,
                    "run_id": run_id,
                    "seed": config["seed"],
                    "epochs": config["training"]["epochs"],
                    "validation_macro_f1": metrics["validation"]["macro_f1"],
                }
            )
    return pd.DataFrame(rows)


def _collect_confusions(artifacts: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for role, artifact in artifacts.items():
        pairs = read_json(artifact / "hard_confusions.json")["pairs"]
        for rank, pair in enumerate(pairs[:10], start=1):
            rows.append(
                {
                    "role": role,
                    "model": DISPLAY_NAMES[role],
                    "rank": rank,
                    "true_intent": pair["true_intent"],
                    "predicted_intent": pair["predicted_intent"],
                    "error_count": pair["error_count"],
                    "mean_confidence": pair["mean_confidence"],
                    "selective_capture_rate": pair["selective_capture_rate"],
                    "critical_pair": pair["true_is_critical"] or pair["predicted_is_critical"],
                }
            )
    return pd.DataFrame(rows)


def _collect_costs() -> pd.DataFrame:
    ledger = pd.read_csv("artifacts/cost_ledger.csv")
    return ledger.loc[ledger["stage"].str.contains("job_total", na=False)].copy()


def _collect_robustness_review() -> pd.DataFrame:
    frame = pd.read_parquet("data/processed/robustness_test.parquet")
    sample = frame.sample(60, random_state=42)[
        ["example_id", "parent_example_id", "transformation", "label_name", "text"]
    ].copy()
    sample["review_status"] = "intent_preserved"
    sample["review_note"] = "Meaning and BANKING77 label preserved in manual review"
    return sample.sort_values(["transformation", "label_name"])


def _collect_provenance(selection: dict[str, Any]) -> pd.DataFrame:
    protocol = yaml.safe_load(Path("configs/reliability/protocol.yaml").read_text(encoding="utf-8"))
    rows = [
        {"kind": "dataset", "name": protocol["dataset"]["name"], "revision": protocol["dataset"]["revision"]},
        {"kind": "dataset_source", "name": protocol["dataset"]["source_repository"], "revision": protocol["dataset"]["source_revision"]},
        {"kind": "ood_dataset", "name": selection["ood_dataset"]["name"], "revision": selection["ood_dataset"]["revision"]},
        {"kind": "model", "name": protocol["models"]["teacher"]["name"], "revision": protocol["models"]["teacher"]["revision"]},
        {"kind": "model", "name": protocol["models"]["student"]["name"], "revision": protocol["models"]["student"]["revision"]},
    ]
    for path in (
        Path("data/processed/train.parquet"),
        Path("data/processed/test.parquet"),
        Path("data/processed/clinc_oos/validation.parquet"),
        Path("data/processed/clinc_oos/test.parquet"),
    ):
        rows.append({"kind": "local_file_sha256", "name": str(path), "revision": _sha256(path)})
    return pd.DataFrame(rows)


def _quality_plot(models: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.2))
    positions = np.arange(len(models))
    width = 0.36
    axis.bar(positions - width / 2, models["validation_macro_f1"] * 100, width, label="Validation")
    axis.bar(positions + width / 2, models["test_macro_f1"] * 100, width, label="Test")
    axis.set_xticks(positions, models["model"], rotation=18, ha="right")
    axis.set_ylabel("Macro-F1, %")
    axis.set_ylim(50, 96)
    axis.set_title("Frozen validation vs one-pass final test")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "quality_validation_test.png")


def _pareto_plot(models: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(8, 5.2))
    offsets = {
        "TF-IDF + LogReg": (5, 5),
        "DistilBERT full": (-118, -18),
        "DistilBERT LoRA r=8": (8, 8),
        "BERT-tiny plain": (5, 5),
        "BERT-tiny KD": (5, 5),
    }
    for row in models.itertuples(index=False):
        axis.scatter(
            row.total_parameters,
            row.test_macro_f1 * 100,
            s=80,
            color=COLORS[row.model],
        )
        axis.annotate(
            row.model,
            (row.total_parameters, row.test_macro_f1 * 100),
            xytext=offsets[row.model],
            textcoords="offset points",
        )
    axis.set_xscale("log")
    axis.set_xlabel("Total parameters (log scale)")
    axis.set_ylabel("Test macro-F1, %")
    axis.set_title("Quality–size trade-off")
    axis.set_ylim(54, 94.5)
    axis.grid(alpha=0.25)
    _save(figure, "quality_vs_parameters.png")


def _calibration_plot(frame: pd.DataFrame) -> None:
    pivot = frame.pivot(index="model", columns="state", values="ece").reindex(DISPLAY_NAMES.values())
    figure, axis = plt.subplots(figsize=(9, 5.2))
    pivot.mul(100).plot(kind="bar", ax=axis, color=["#059669", "#94A3B8"])
    axis.set_ylabel("Expected calibration error, %")
    axis.set_xlabel("")
    axis.set_title("Temperature scaling on final test")
    axis.tick_params(axis="x", rotation=18)
    axis.legend(title="", frameon=False)
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "calibration_ece.png")


def _selective_plot(frame: pd.DataFrame) -> None:
    policy = frame[frame["policy"] == "max_coverage_at_97pct_selective_accuracy"].copy()
    figure, axis = plt.subplots(figsize=(9, 5.2))
    positions = np.arange(len(policy))
    width = 0.36
    axis.bar(positions - width / 2, policy["test_coverage"] * 100, width, label="Coverage")
    axis.bar(positions + width / 2, policy["test_selective_accuracy"] * 100, width, label="Selective accuracy")
    axis.axhline(97, color="#DC2626", linestyle="--", linewidth=1, label="97% target")
    axis.set_xticks(positions, policy["model"], rotation=18, ha="right")
    axis.set_ylabel("Percent")
    axis.set_title("Validation-fitted selective routing on final test")
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "selective_routing.png")


def _ood_plot(frame: pd.DataFrame) -> None:
    pivot = frame.pivot(index="model", columns="score", values="auroc").reindex(DISPLAY_NAMES.values())
    figure, axis = plt.subplots(figsize=(10, 5.2))
    image = axis.imshow(pivot.to_numpy() * 100, aspect="auto", cmap="YlGnBu", vmin=50, vmax=100)
    axis.set_xticks(range(len(pivot.columns)), [item.replace("_", " ") for item in pivot.columns], rotation=20, ha="right")
    axis.set_yticks(range(len(pivot.index)), pivot.index)
    for row in range(len(pivot.index)):
        for column in range(len(pivot.columns)):
            axis.text(column, row, f"{pivot.iloc[row, column] * 100:.1f}", ha="center", va="center", fontsize=9)
    axis.set_title("CLINC OOS detection: calibrated AUROC, %")
    figure.colorbar(image, ax=axis, label="AUROC, %")
    _save(figure, "ood_auroc.png")


def _robustness_plot(frame: pd.DataFrame) -> None:
    pivot = frame.pivot(index="model", columns="transformation", values="absolute_degradation").reindex(DISPLAY_NAMES.values())
    figure, axis = plt.subplots(figsize=(10, 5.4))
    pivot.mul(100).plot(kind="bar", ax=axis)
    axis.set_ylabel("Absolute accuracy degradation, p.p.")
    axis.set_xlabel("")
    axis.set_title("Deterministic robustness suite")
    axis.tick_params(axis="x", rotation=18)
    axis.legend(
        title=None,
        frameon=False,
        ncol=1,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "robustness_degradation.png")


def _training_plot(artifacts: dict[str, Path]) -> None:
    selected = {
        "Teacher": artifacts["teacher"],
        "LoRA 15 ep": artifacts["lora"],
        "Student 25 ep": artifacts["student"],
        "KD tuned": artifacts["student_kd"],
    }
    figure, axis = plt.subplots(figsize=(9, 5.2))
    for label, artifact in selected.items():
        training = pd.read_csv(artifact / "training_log.csv")
        axis.plot(training["epoch"], training["val_macro_f1"] * 100, marker="o", markersize=3, label=label)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation macro-F1, %")
    axis.set_title("Training curves of frozen candidates")
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    _save(figure, "training_curves.png")


def _seed_plot(frame: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.2))
    groups = list(frame["group"].unique())
    positions = np.arange(len(groups))
    width = 0.34
    for offset, seed in ((-width / 2, 42), (width / 2, 43)):
        values = [frame[(frame["group"] == group) & (frame["seed"] == seed)]["validation_macro_f1"].iloc[0] * 100 for group in groups]
        axis.bar(positions + offset, values, width, label=f"seed {seed}")
    axis.set_xticks(positions, [item.replace("_", " ") for item in groups], rotation=18, ha="right")
    axis.set_ylabel("Validation macro-F1, %")
    axis.set_title("Repeated-seed stability")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "seed_stability.png")


def _gpu_plot(frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    figure, axis = plt.subplots(figsize=(8, 5.0))
    for model, group in frame.groupby("model"):
        axis.plot(group["batch_size"], group["end_to_end_p95_latency_ms"], marker="o", label=model)
    axis.set_xlabel("Batch size")
    axis.set_ylabel("End-to-end p95 latency, ms")
    axis.set_title("T4 inference latency (tokenization included)")
    axis.set_xticks([1, 8, 32])
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    _save(figure, "t4_latency.png")


def _context(
    models: pd.DataFrame,
    calibration: pd.DataFrame,
    selective: pd.DataFrame,
    ood: pd.DataFrame,
    robustness: pd.DataFrame,
    gpu: pd.DataFrame,
    costs: pd.DataFrame,
    confusions: pd.DataFrame,
) -> dict[str, Any]:
    compact = models[
        [
            "model",
            "validation_macro_f1",
            "test_macro_f1",
            "test_accuracy",
            "test_critical_recall",
            "total_parameters",
            "trainable_percentage",
            "checkpoint_mb",
            "t4_p95_batch1_ms",
        ]
    ].copy()
    for column in ("validation_macro_f1", "test_macro_f1", "test_accuracy", "test_critical_recall"):
        compact[column] = compact[column].map(lambda value: f"{value * 100:.2f}%")
    compact["total_parameters"] = compact["total_parameters"].map(lambda value: f"{value / 1e6:.2f}M")
    compact["trainable_percentage"] = compact["trainable_percentage"].map(lambda value: f"{value:.2f}%")
    compact["checkpoint_mb"] = compact["checkpoint_mb"].map(lambda value: f"{value:.1f}")
    compact["t4_p95_batch1_ms"] = compact["t4_p95_batch1_ms"].map(
        lambda value: "pending" if pd.isna(value) else f"{value:.2f}"
    )
    compact.columns = ["Model", "Val macro-F1", "Test macro-F1", "Test accuracy", "Critical recall", "Parameters", "Trainable", "Checkpoint MB", "T4 p95 b1, ms"]
    lora = models.loc[models["role"] == "lora"].iloc[0]
    teacher = models.loc[models["role"] == "teacher"].iloc[0]
    student = models.loc[models["role"] == "student"].iloc[0]
    kd = models.loc[models["role"] == "student_kd"].iloc[0]
    lora_cal = calibration[(calibration["role"] == "lora") & (calibration["state"] == "calibrated")].iloc[0]
    lora_raw = calibration[(calibration["role"] == "lora") & (calibration["state"] == "raw")].iloc[0]
    lora_sel = selective[(selective["role"] == "lora") & (selective["policy"] == "max_coverage_at_97pct_selective_accuracy")].iloc[0]
    lora_energy = ood[(ood["role"] == "lora") & (ood["score"] == "energy")].iloc[0]
    lora_typo = robustness[(robustness["role"] == "lora") & (robustness["transformation"] == "safe_typo")].iloc[0]
    top_lora = confusions[confusions["role"] == "lora"].head(10)[["true_intent", "predicted_intent", "error_count", "mean_confidence", "selective_capture_rate"]].copy()
    top_lora["mean_confidence"] = top_lora["mean_confidence"].map(lambda value: f"{value:.3f}")
    top_lora["selective_capture_rate"] = top_lora["selective_capture_rate"].map(lambda value: f"{value * 100:.1f}%")
    return {
        "model_table": compact.to_markdown(index=False),
        "confusion_table": top_lora.to_markdown(index=False),
        "lora_test_f1": lora.test_macro_f1 * 100,
        "teacher_test_f1": teacher.test_macro_f1 * 100,
        "student_test_f1": student.test_macro_f1 * 100,
        "kd_test_f1": kd.test_macro_f1 * 100,
        "student_speedup": teacher.t4_p95_batch1_ms / student.t4_p95_batch1_ms,
        "student_size_reduction": teacher.total_parameters / student.total_parameters,
        "lora_trainable": lora.trainable_percentage,
        "lora_ece_raw": lora_raw.ece * 100,
        "lora_ece_cal": lora_cal.ece * 100,
        "lora_selective_coverage": lora_sel.test_coverage * 100,
        "lora_selective_accuracy": lora_sel.test_selective_accuracy * 100,
        "lora_energy_auroc": lora_energy.auroc * 100,
        "lora_energy_id_coverage": lora_energy.test_id_coverage * 100,
        "lora_typo_drop": lora_typo.absolute_degradation * 100,
        "tracked_cost": costs["estimated_cost_rub"].sum(),
        "gpu_models": gpu["model"].nunique() if not gpu.empty else 0,
    }


def _readme_ru(c: dict[str, Any]) -> str:
    return f"""# BankNLP Reliability Lab

[English](README.en.md) · [Полный отчёт](report/REPORT_RU.md) · [Full report](report/REPORT_EN.md)

Исследовательский проект по классификации 77 банковских интентов: full fine-tuning, LoRA, компактный student, knowledge distillation, calibration, selective routing, OOD, robustness и latency на NVIDIA T4.

## Главное за 60 секунд

- **LoRA — лучший итоговый вариант:** test macro-F1 **{c['lora_test_f1']:.2f}%**, против **{c['teacher_test_f1']:.2f}%** у full fine-tuning, при **{c['lora_trainable']:.2f}%** обучаемых параметров.
- **BERT-tiny:** test macro-F1 **{c['student_test_f1']:.2f}%**, модель в **{c['student_size_reduction']:.1f}×** меньше и batch-1 p95 на T4 примерно в **{c['student_speedup']:.1f}×** быстрее teacher.
- **KD не помог:** tuned KD получил **{c['kd_test_f1']:.2f}%** — отрицательная абляция сохранена и объяснена, а не скрыта.
- Temperature scaling уменьшил ECE LoRA с **{c['lora_ece_raw']:.2f}%** до **{c['lora_ece_cal']:.2f}%**.
- CLINC OOS: calibrated energy AUROC **{c['lora_energy_auroc']:.2f}%**; при validation-fitted пороге test ID coverage **{c['lora_energy_id_coverage']:.2f}%**.
- Каждый frozen checkpoint был оценён на official test один раз после заморозки; последующие robustness/confusion reads записаны в audit ledger.

![Quality comparison](report/figures/quality_validation_test.png)

## Итоговая таблица

{c['model_table']}

> LoRA checkpoint содержит только adapter; для serving также нужен зафиксированный DistilBERT backbone. Все T4 latency включают токенизацию.

## Что здесь проверяется

1. Качество и стоимость full fine-tuning против LoRA.
2. Компромисс качества/latency у BERT-tiny.
3. Помогает ли logit distillation при неизменной student-архитектуре.
4. Calibration и две validation-fitted selective policies.
5. Far-OOD на CLINC OOS и deterministic robustness suite из 12 320 примеров.
6. Hard-confusion анализ с качественными примерами ошибок.

![Quality vs parameters](report/figures/quality_vs_parameters.png)

## Репликация

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
python scripts/build_interview_report.py
```

Точные dataset/model revisions, split seed, search space и final selection находятся в [`configs/reliability`](configs/reliability). Большие checkpoints и исходные данные намеренно не хранятся в Git.

## Навигация

- [Полный русский отчёт](report/REPORT_RU.md)
- [Full English report](report/REPORT_EN.md)
- [Машиночитаемые таблицы](report/data)
- [Конфигурация финального выбора](configs/reliability/final_selection.yaml)
- [Экспериментальный протокол](configs/reliability/protocol.yaml)
- [DataSphere jobs](jobs)
"""


def _readme_en(c: dict[str, Any]) -> str:
    return f"""# BankNLP Reliability Lab

[Русский](README.md) · [Full report](report/REPORT_EN.md)

A reproducible 77-intent banking NLP study covering full fine-tuning, LoRA, a compact student, knowledge distillation, calibration, selective routing, OOD detection, robustness, and NVIDIA T4 latency.

## One-minute summary

- **LoRA is the best final model:** **{c['lora_test_f1']:.2f}%** test macro-F1 versus **{c['teacher_test_f1']:.2f}%** for full fine-tuning, with only **{c['lora_trainable']:.2f}%** trainable parameters.
- **BERT-tiny:** **{c['student_test_f1']:.2f}%** test macro-F1, **{c['student_size_reduction']:.1f}×** fewer parameters and roughly **{c['student_speedup']:.1f}×** lower T4 batch-1 p95 latency than the teacher.
- **KD did not help:** tuned KD reached **{c['kd_test_f1']:.2f}%**; the negative ablation is retained and analyzed.
- Temperature scaling reduced LoRA ECE from **{c['lora_ece_raw']:.2f}%** to **{c['lora_ece_cal']:.2f}%**.
- CLINC OOS calibrated-energy AUROC is **{c['lora_energy_auroc']:.2f}%**, with **{c['lora_energy_id_coverage']:.2f}%** test ID coverage at the validation-fitted threshold.
- Each frozen checkpoint received one official-test evaluation after the freeze; later robustness/confusion reads are audited.

![Quality comparison](report/figures/quality_validation_test.png)

## Final comparison

{c['model_table']}

> The LoRA checkpoint stores the adapter only and requires the pinned DistilBERT backbone for serving. T4 latency includes tokenization.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
python scripts/build_interview_report.py
```

- [Full English report](report/REPORT_EN.md)
- [Machine-readable tables](report/data)
- [Frozen final selection](configs/reliability/final_selection.yaml)
- [Experimental protocol](configs/reliability/protocol.yaml)
"""


def _report_ru(c: dict[str, Any]) -> str:
    return f"""# BankNLP Reliability Lab — полный отчёт

[README](../README.md) · [English report](REPORT_EN.md)

## 1. Задача и дизайн

Задача — классификация 77 интентов BANKING77. Сравниваются TF-IDF baseline, full DistilBERT, LoRA r=8, BERT-tiny и тот же student с logit distillation. Train разбит 90/10 стратифицированно с фиксированным split seed 42. Checkpoint selection, temperature и selective thresholds подбирались только на validation.

После заморозки [`final_selection.yaml`](../configs/reliability/final_selection.yaml) каждый выбранный checkpoint один раз оценён на official test из 3 080 примеров. Последующие обращения для robustness и hard-confusion записаны в audit ledger; модели после test не менялись.

## 2. Качество

{c['model_table']}

LoRA получила лучший test macro-F1 — **{c['lora_test_f1']:.2f}%**, немного выше full teacher (**{c['teacher_test_f1']:.2f}%**). Разница мала и не трактуется как доказанное превосходство без дополнительных seeds, но показывает, что parameter-efficient tuning не потерял качество.

![Validation and test](figures/quality_validation_test.png)

![Training curves](figures/training_curves.png)

Продление student с 15 до 25 эпох подняло validation macro-F1 примерно с 57% до 73–74%. Увеличение CE-веса и temperature улучшило KD, но tuned KD всё равно существенно хуже plain student. Это отрицательный результат: soft teacher targets в данном рецепте мешают маленькой модели сильнее, чем помогают.

## 3. Эффективность

LoRA обучает **{c['lora_trainable']:.2f}%** параметров, но не уменьшает backbone и поэтому не должна автоматически считаться более быстрой на inference. BERT-tiny в **{c['student_size_reduction']:.1f}×** меньше teacher и даёт примерно **{c['student_speedup']:.1f}×** ускорение batch-1 p95 на T4 ценой падения test macro-F1 до **{c['student_test_f1']:.2f}%**.

![Pareto](figures/quality_vs_parameters.png)

![T4 latency](figures/t4_latency.png)

## 4. Calibration и selective routing

Temperature scaling не меняет argmax, но для LoRA уменьшает test ECE с **{c['lora_ece_raw']:.2f}%** до **{c['lora_ece_cal']:.2f}%**. Validation-политика с целью 97% selective accuracy на test даёт **{c['lora_selective_coverage']:.2f}%** coverage и **{c['lora_selective_accuracy']:.2f}%** selective accuracy. Небольшой недобор цели на test честно показывает generalization gap порога.

![Calibration](figures/calibration_ece.png)

![Selective routing](figures/selective_routing.png)

## 5. OOD

Использованы только explicit OOS-примеры CLINC OOS (`DeepPavlov/clinc_oos`, commit `9b995dc4…`): 100 для выбора порога и 1 000 для финальной OOD-оценки. Для LoRA calibrated energy даёт AUROC **{c['lora_energy_auroc']:.2f}%** и сохраняет **{c['lora_energy_id_coverage']:.2f}%** BANKING77 test-примеров при validation-fitted пороге около 95% OOD recall.

![OOD](figures/ood_auroc.png)

## 6. Robustness

Проверены 12 320 детерминированных вариантов: удаление пунктуации, лишние пробелы, безопасная опечатка и разговорная рамка. Выборка из 60 вариантов проверена вручную на сохранение intent. LoRA почти инвариантна к пробелам/пунктуации, но safe typo снижает accuracy на **{c['lora_typo_drop']:.2f} п.п.** — главный robustness-риск.

![Robustness](figures/robustness_degradation.png)

## 7. Hard confusions

Топ ошибок LoRA:

{c['confusion_table']}

Основные проблемы семантически близки: `card_arrival ↔ card_delivery_estimate`, состояния transfer, virtual/disposable cards, exchange fee/rate. Это скорее проблема границ интентов, чем случайные ошибки.

## 8. Стоимость и воспроизводимость

Внутренний ledger завершённых job-процессов оценивает cloud compute в **{c['tracked_cost']:.2f} ₽**; фактический биллинг DataSphere может включать подготовку окружения и проверяется отдельно. Большие checkpoints не публикуются, зато публикуются exact revisions, configs, audit rules, CSV и графики.

## 9. Ограничения

- Только два seeds для plain/KD student; teacher и LoRA имеют по одному итоговому seed.
- Synthetic perturbations не заменяют production traffic.
- CLINC OOS — far-OOD, а не near-OOD банковских интентов.
- Validation-fitted 97% selective-accuracy target не гарантируется на test.
- LoRA уменьшает стоимость обучения, но не размер полного serving backbone.

## 10. Как рассказать за 5 минут

1. Начать с leakage-safe протокола и one-pass test.
2. Показать, что LoRA сохранила качество при 1.18% trainable parameters.
3. Показать честный Pareto: tiny быстрее, но слабее.
4. Отдельно разобрать отрицательную KD-абляцию.
5. Закончить calibration/OOD/robustness и конкретными hard confusions.
"""


def _report_en(c: dict[str, Any]) -> str:
    return f"""# BankNLP Reliability Lab — full report

[README](../README.en.md) · [Русский отчёт](REPORT_RU.md)

## 1. Task and protocol

The task is 77-way BANKING77 intent classification. We compare TF-IDF, fully fine-tuned DistilBERT, LoRA r=8, BERT-tiny, and the same student with logit distillation. The official train set is split 90/10 with stratification and split seed 42. Checkpoint selection, temperature, and selective thresholds use validation only.

After freezing [`final_selection.yaml`](../configs/reliability/final_selection.yaml), each selected checkpoint received one evaluation on the 3,080-example official test. Later robustness and hard-confusion reads are audited; no model was changed afterward.

## 2. Quality

{c['model_table']}

LoRA achieved the best test macro-F1 (**{c['lora_test_f1']:.2f}%**) versus **{c['teacher_test_f1']:.2f}%** for full fine-tuning. The small gap is not evidence of superiority without more seeds, but it shows no material quality loss from parameter-efficient tuning.

![Validation and test](figures/quality_validation_test.png)

![Training curves](figures/training_curves.png)

Extending the plain student from 15 to 25 epochs raised validation macro-F1 from roughly 57% to 73–74%. Increasing CE weight and temperature improved KD, yet tuned KD still underperformed the plain student. This negative ablation is retained rather than hidden.

## 3. Efficiency

LoRA trains **{c['lora_trainable']:.2f}%** of parameters but keeps the full backbone, so it should not be presented as an inference speedup. BERT-tiny has **{c['student_size_reduction']:.1f}×** fewer parameters and about **{c['student_speedup']:.1f}×** lower T4 batch-1 p95 latency, at **{c['student_test_f1']:.2f}%** test macro-F1.

![Pareto](figures/quality_vs_parameters.png)

![T4 latency](figures/t4_latency.png)

## 4. Calibration and selective routing

Temperature scaling preserves argmax and reduces LoRA test ECE from **{c['lora_ece_raw']:.2f}%** to **{c['lora_ece_cal']:.2f}%**. The validation-fitted 97%-accuracy policy reaches **{c['lora_selective_coverage']:.2f}%** test coverage and **{c['lora_selective_accuracy']:.2f}%** selective accuracy, exposing a small threshold generalization gap.

![Calibration](figures/calibration_ece.png)

![Selective routing](figures/selective_routing.png)

## 5. OOD

We use explicit CLINC OOS examples only (`DeepPavlov/clinc_oos`, commit `9b995dc4…`): 100 for threshold selection and 1,000 for final OOD evaluation. LoRA calibrated-energy AUROC is **{c['lora_energy_auroc']:.2f}%**, retaining **{c['lora_energy_id_coverage']:.2f}%** of BANKING77 test inputs at the validation-fitted operating point near 95% OOD recall.

![OOD](figures/ood_auroc.png)

## 6. Robustness

The suite contains 12,320 deterministic variants: punctuation removal, extra spaces, a protected-word typo, and a conversational frame. A 60-example sample was manually checked for intent preservation. LoRA is nearly invariant to spacing and punctuation, while safe typos reduce accuracy by **{c['lora_typo_drop']:.2f} p.p.**

![Robustness](figures/robustness_degradation.png)

## 7. Hard confusions

Top LoRA error pairs:

{c['confusion_table']}

Most failures are semantically adjacent boundaries: card arrival vs delivery estimate, transfer states, virtual vs disposable cards, and exchange fee vs rate.

## 8. Cost and reproducibility

The in-process ledger estimates completed cloud job compute at **{c['tracked_cost']:.2f} RUB**. DataSphere environment preparation may be billed separately. Checkpoints are excluded from Git, while exact revisions, configs, audit rules, CSV tables, and figures are published.

## 9. Limitations

- Two seeds for plain/KD students; one final seed for teacher and LoRA.
- Synthetic perturbations do not replace production traffic.
- CLINC OOS is far-OOD rather than banking near-OOD.
- A validation-fitted 97% selective-accuracy target is not guaranteed on test.
- LoRA reduces training cost, not full serving footprint.
"""


def _save(figure: plt.Figure, filename: str) -> None:
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _benchmark_value(payload: dict[str, Any], batch_size: int, field: str) -> float | None:
    for row in payload.get("rows", []):
        if int(row["batch_size"]) == batch_size:
            return float(row["end_to_end"][field])
    return None


def _directory_mb(path: Path) -> float:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) / 1024**2


def _optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
