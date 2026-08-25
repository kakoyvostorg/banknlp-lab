from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from banknlp.config import ensure_dir, write_json
from banknlp.data.preprocess import build_label_mapping, preprocess_frame, validate_columns

BANKING77_DATASET_REVISION = "90d4e2ee5521c04fc1488f065b8b083658768c57"
BANKING77_SOURCE_REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BANKING77_TRAIN_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    f"{BANKING77_SOURCE_REVISION}/banking_data/train.csv"
)
BANKING77_TEST_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    f"{BANKING77_SOURCE_REVISION}/banking_data/test.csv"
)
BANKING77_LABELS = [
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]


def _dataset_to_frame(split: Any, split_name: str, label_names: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(split)
    frame = frame.rename(columns={"label": "label_id"})
    frame["label_name"] = frame["label_id"].map(lambda label_id: label_names[int(label_id)])
    frame["split"] = split_name
    frame = frame[["text", "label_id", "label_name", "split"]]
    frame = preprocess_frame(frame)
    validate_columns(frame)
    return frame


def download_banking77(
    output_dir: str | Path,
    *,
    revision: str = BANKING77_DATASET_REVISION,
) -> dict[str, Any]:
    output_path = ensure_dir(output_dir)
    train_df, test_df, label_names, source = _load_banking77_frames(revision)

    train_df.to_parquet(output_path / "train.parquet", index=False)
    test_df.to_parquet(output_path / "test.parquet", index=False)

    mapping = build_label_mapping(label_names)
    write_json(output_path / "labels.json", mapping)

    report = build_dataset_report(train_df, test_df, label_names)
    report.update(
        {
            "dataset_revision": revision,
            "resolved_source": source,
            "source_revision": BANKING77_SOURCE_REVISION,
        }
    )
    report["artifacts"] = {
        "train_sha256": _file_sha256(output_path / "train.parquet"),
        "test_sha256": _file_sha256(output_path / "test.parquet"),
        "labels_sha256": _file_sha256(output_path / "labels.json"),
    }
    write_json(output_path / "dataset_report.json", report)
    return report


def download_banking77_train_only(output_dir: str | Path) -> dict[str, Any]:
    """Prepare only the official training split for pre-test cloud smoke checks."""
    output_path = ensure_dir(output_dir)
    train_df = _csv_to_frame(BANKING77_TRAIN_URL, "train", BANKING77_LABELS)
    train_path = output_path / "train.parquet"
    labels_path = output_path / "labels.json"
    train_df.to_parquet(train_path, index=False)
    write_json(labels_path, build_label_mapping(BANKING77_LABELS))
    report = {
        "dataset": "PolyAI/banking77",
        "dataset_revision": BANKING77_DATASET_REVISION,
        "resolved_source": "PolyAI-LDN/task-specific-datasets",
        "source_revision": BANKING77_SOURCE_REVISION,
        "prepared_splits": ["train"],
        "num_labels": len(BANKING77_LABELS),
        "num_train": int(len(train_df)),
        "labels": BANKING77_LABELS,
        "train_label_distribution": (
            train_df["label_name"]
            .value_counts()
            .reindex(BANKING77_LABELS, fill_value=0)
            .astype(int)
            .to_dict()
        ),
        "artifacts": {
            "train_sha256": _file_sha256(train_path),
            "labels_sha256": _file_sha256(labels_path),
        },
    }
    write_json(output_path / "dataset_report.json", report)
    return report


def build_dataset_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_names: list[str],
) -> dict[str, Any]:
    distribution = (
        train_df["label_name"]
        .value_counts()
        .reindex(label_names, fill_value=0)
        .astype(int)
        .to_dict()
    )
    return {
        "dataset": "PolyAI/banking77",
        "num_labels": len(label_names),
        "num_train": int(len(train_df)),
        "num_test": int(len(test_df)),
        "labels": label_names,
        "train_label_distribution": distribution,
        "test_label_distribution": (
            test_df["label_name"]
            .value_counts()
            .reindex(label_names, fill_value=0)
            .astype(int)
            .to_dict()
        ),
    }


def load_processed_data(
    train_path: str | Path, test_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    validate_columns(train_df)
    validate_columns(test_df)
    return preprocess_frame(train_df), preprocess_frame(test_df)


def _load_banking77_frames(
    revision: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], str]:
    from datasets import load_dataset

    try:
        dataset = load_dataset("PolyAI/banking77", revision=revision)
        label_feature = dataset["train"].features["label"]
        label_names = list(label_feature.names)
        train_df = _dataset_to_frame(dataset["train"], "train", label_names)
        test_df = _dataset_to_frame(dataset["test"], "test", label_names)
        return train_df, test_df, label_names, "huggingface:PolyAI/banking77"
    except (ImportError, ModuleNotFoundError, RuntimeError):
        label_names = BANKING77_LABELS
        return (
            _csv_to_frame(BANKING77_TRAIN_URL, "train", label_names),
            _csv_to_frame(BANKING77_TEST_URL, "test", label_names),
            label_names,
            "github:PolyAI-LDN/task-specific-datasets",
        )


def _csv_to_frame(source: str, split_name: str, label_names: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(source)
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    label_column = "label" if "label" in frame.columns else "category"
    frame["label_name"] = frame[label_column].astype(str)
    unknown_labels = sorted(set(frame["label_name"]) - set(label_to_id))
    if unknown_labels:
        raise ValueError(f"Unknown BANKING77 labels in {source}: {unknown_labels}")
    frame["label_id"] = frame["label_name"].map(label_to_id).astype(int)
    frame["split"] = split_name
    frame = frame[["text", "label_id", "label_name", "split"]]
    frame = preprocess_frame(frame)
    validate_columns(frame)
    return frame


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
