from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from banknlp.config import ensure_dir, write_json
from banknlp.data.ids import attach_stable_ids


def download_clinc_oos(
    output_dir: str | Path,
    *,
    revision: str = "main",
    dataset_name: str = "DeepPavlov/clinc_oos",
    dataset_config: str = "plus",
) -> dict[str, Any]:
    """Prepare only explicit OOS validation/test examples from CLINC OOS."""
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, dataset_config, revision=revision)
    saved = {}
    for source_split, output_name in (("validation", "validation"), ("test", "test")):
        split = dataset[source_split]
        frame = pd.DataFrame(split)
        required = {"text", "label", "label_text"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"CLINC OOS split is missing columns: {missing}")
        frame = frame[frame["label_text"].astype(str).str.lower() == "oos"].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"CLINC OOS {source_split} contains no explicit oos rows")
        frame = frame.rename(columns={"label": "source_label_id"})
        frame["label_id"] = -1
        frame["label_name"] = "__ood__"
        frame["split"] = f"ood_{output_name}"
        frame = attach_stable_ids(frame, split=f"ood_{output_name}")
        target = ensure_dir(output_dir) / f"{output_name}.parquet"
        frame.to_parquet(target, index=False)
        saved[output_name] = {"path": str(target), "examples": int(len(frame))}
    metadata = {
        "dataset": dataset_name,
        "config": dataset_config,
        "revision": revision,
        "protocol": "explicit_oos_examples_only",
        "splits": saved,
    }
    write_json(Path(output_dir) / "metadata.json", metadata)
    return metadata
