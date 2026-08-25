from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import torch
import typer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.config import write_json  # noqa: E402
from banknlp.evaluation.efficiency import benchmark_callable, checkpoint_size_mb  # noqa: E402
from banknlp.utils import resolve_device  # noqa: E402

app = typer.Typer(help="Benchmark model-only and end-to-end transformer inference.")


@app.command()
def main(
    checkpoint: Annotated[Path, typer.Option(help="Saved model or PEFT checkpoint.")],
    output: Annotated[Path, typer.Option(help="Benchmark JSON output.")],
    device: Annotated[str, typer.Option(help="cpu, mps, cuda, or auto.")] = "auto",
    iterations: Annotated[int, typer.Option(help="Measured iterations per batch size.")] = 200,
    warmup: Annotated[int, typer.Option(help="Warmup iterations per batch size.")] = 30,
    max_length: Annotated[int, typer.Option(help="Maximum token length.")] = 96,
) -> None:
    benchmark_model(
        checkpoint=checkpoint,
        output=output,
        device=device,
        iterations=iterations,
        warmup=warmup,
        max_length=max_length,
    )


def benchmark_model(
    checkpoint: Path,
    output: Path,
    device: str = "auto",
    iterations: int = 200,
    warmup: int = 30,
    max_length: int = 96,
) -> None:
    """Benchmark a checkpoint without depending on Typer's CLI parsing."""
    resolved = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = _load_model(checkpoint)
    model.to(resolved).eval()
    synchronize = torch.cuda.synchronize if resolved.type == "cuda" else None
    rows = []
    for batch_size in (1, 8, 32):
        texts = ["Please help me with a card payment I do not recognise."] * batch_size
        encoded = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(resolved) for key, value in encoded.items()}

        def model_only(encoded: dict[str, torch.Tensor] = encoded) -> None:
            with torch.no_grad():
                model(**encoded)

        def end_to_end(texts: list[str] = texts) -> None:
            batch = tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {key: value.to(resolved) for key, value in batch.items()}
            with torch.no_grad():
                model(**batch)

        rows.append(
            {
                "batch_size": batch_size,
                "model_only": benchmark_callable(
                    model_only,
                    batch_size=batch_size,
                    warmup_iterations=warmup,
                    measured_iterations=iterations,
                    synchronize=synchronize,
                ),
                "end_to_end": benchmark_callable(
                    end_to_end,
                    batch_size=batch_size,
                    warmup_iterations=warmup,
                    measured_iterations=iterations,
                    synchronize=synchronize,
                ),
            }
        )
    write_json(
        output,
        {
            "checkpoint": str(checkpoint),
            "checkpoint_mb": checkpoint_size_mb(checkpoint),
            "device": str(resolved),
            "torch": torch.__version__,
            "precision": str(next(model.parameters()).dtype),
            "rows": rows,
        },
    )
    if resolved.type == "cuda":
        torch.cuda.empty_cache()
    typer.echo(f"Saved benchmark to {output}")


def _load_model(checkpoint: Path) -> Any:
    if (checkpoint / "adapter_config.json").exists():
        try:
            from peft import AutoPeftModelForSequenceClassification
        except ImportError as exc:
            raise RuntimeError("PEFT checkpoint benchmarking requires peft") from exc
        return AutoPeftModelForSequenceClassification.from_pretrained(checkpoint)
    return AutoModelForSequenceClassification.from_pretrained(checkpoint)


if __name__ == "__main__":
    app()
