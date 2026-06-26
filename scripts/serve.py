from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn

try:
    from scripts._bootstrap import add_project_root_to_path
except ModuleNotFoundError:
    from _bootstrap import add_project_root_to_path

add_project_root_to_path()

from banknlp.api.main import create_app  # noqa: E402
from banknlp.config import load_yaml  # noqa: E402

app = typer.Typer(help="Serve BankNLP Lab FastAPI inference API.")


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="Path to inference YAML config.")] = Path(
        "configs/inference.yaml"
    ),
) -> None:
    loaded_config = load_yaml(config)
    api_config = loaded_config.get("api", {})
    fastapi_app = create_app(config_path=config)
    uvicorn.run(
        fastapi_app,
        host=str(api_config.get("host", "0.0.0.0")),
        port=int(api_config.get("port", 8000)),
        reload=bool(api_config.get("reload", False)),
    )


if __name__ == "__main__":
    app()
