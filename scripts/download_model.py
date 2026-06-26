from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from huggingface_hub import snapshot_download  # noqa: E402

app = typer.Typer(help="Pre-download Hugging Face model files into the local cache.")


@app.command()
def main(
    model: Annotated[str, typer.Option(help="Hugging Face model id.")] = "distilbert-base-uncased",
    cache_dir: Annotated[Path | None, typer.Option(help="Optional Hugging Face cache dir.")] = None,
) -> None:
    path = snapshot_download(
        repo_id=model,
        cache_dir=cache_dir,
        resume_download=True,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "model.safetensors",
        ],
    )
    typer.echo(f"Model files are available at: {path}")


if __name__ == "__main__":
    app()
