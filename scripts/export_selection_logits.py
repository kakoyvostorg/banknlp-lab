from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import load_yaml  # noqa: E402
from banknlp.data.ids import attach_stable_ids  # noqa: E402
from scripts.export_logits import export_aligned_logits  # noqa: E402


def main(selection_path: Path, input_path: Path, output_name: str, device: str) -> None:
    selection = load_yaml(selection_path)
    frame: pd.DataFrame | None = None
    for role, selected in selection["models"].items():
        artifact_dir = Path("artifacts/runs") / str(selected["run_id"])
        output = artifact_dir / output_name
        if output.is_file():
            continue
        if role == "baseline":
            if frame is None:
                frame = pd.read_parquet(input_path)
                if "label_id" not in frame:
                    frame["label_id"] = -1
                if "split" not in frame:
                    frame["split"] = "external"
                if "example_id" not in frame:
                    frame = attach_stable_ids(frame)
            model = joblib.load(artifact_dir / "checkpoint/model.joblib")
            probabilities = model.predict_proba(frame["text"].tolist())
            np.savez_compressed(
                output,
                example_ids=frame["example_id"].to_numpy(dtype="U64"),
                logits=np.log(np.clip(probabilities, 1e-12, 1.0)),
                labels=frame["label_id"].to_numpy(dtype=int),
            )
        else:
            export_aligned_logits(
                checkpoint=artifact_dir / "checkpoint",
                input_path=input_path,
                output=output,
                device=device,
                batch_size=64,
            )
        print(f"{role}: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export one split for the frozen model selection.")
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("configs/reliability/final_selection.yaml"),
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()
    main(arguments.selection, arguments.input, arguments.output_name, arguments.device)
