FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY banknlp ./banknlp
COPY scripts ./scripts
COPY configs ./configs

RUN pip install --upgrade pip \
    && pip install ".[dev]"

EXPOSE 8000

CMD ["python", "scripts/serve.py", "--config", "configs/inference.yaml"]
