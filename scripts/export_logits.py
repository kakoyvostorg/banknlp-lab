from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.data.ids import attach_stable_ids  # noqa: E402
from banknlp.experiments.runner import ReliabilityDataset, evaluate_logits  # noqa: E402
from banknlp.models.checkpoint_loader import load_sequence_classifier  # noqa: E402
from banknlp.utils import resolve_device  # noqa: E402

app = typer.Typer(help="Export ID-aligned logits for an ID, OOD, or robustness parquet split.")


@app.command()
def main(
    checkpoint: Annotated[Path, typer.Option(help="Model or PEFT checkpoint.")],
    input_path: Annotated[Path, typer.Option("--input", help="Input parquet.")],
    output: Annotated[Path, typer.Option(help="Compressed logits NPZ.")],
    device: Annotated[str, typer.Option(help="cpu, mps, cuda, or auto.")] = "auto",
    batch_size: Annotated[int, typer.Option(help="Evaluation batch size.")] = 32,
    max_length: Annotated[int, typer.Option(help="Maximum token length.")] = 96,
) -> None:
    count = export_aligned_logits(
        checkpoint=checkpoint,
        input_path=input_path,
        output=output,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    typer.echo(f"Saved {count} aligned logits to {output}")


def export_aligned_logits(
    checkpoint: Path,
    input_path: Path,
    output: Path,
    device: str = "auto",
    batch_size: int = 32,
    max_length: int = 96,
) -> int:
    frame = pd.read_parquet(input_path)
    if "label_id" not in frame:
        frame["label_id"] = -1
    if "split" not in frame:
        frame["split"] = "external"
    if "example_id" not in frame:
        frame = attach_stable_ids(frame)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = load_sequence_classifier(checkpoint)
    resolved = resolve_device(device)
    model.to(resolved)
    loader = DataLoader(
        ReliabilityDataset(frame, tokenizer, max_length), batch_size=batch_size, shuffle=False
    )
    outputs = evaluate_logits(model, loader, resolved)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **outputs)
    return len(frame)


if __name__ == "__main__":
    app()
