from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class SklearnBaselineConfig:
    max_features: int = 40000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_iter: int = 2000
    class_weight: str | None = None
    solver: str = "lbfgs"
    n_jobs: int | None = None

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> SklearnBaselineConfig:
        ngram_range = tuple(payload.get("ngram_range", (1, 2)))
        if len(ngram_range) != 2:
            raise ValueError("ngram_range must contain exactly two integers.")
        return cls(
            max_features=int(payload.get("max_features", cls.max_features)),
            ngram_range=(int(ngram_range[0]), int(ngram_range[1])),
            min_df=int(payload.get("min_df", cls.min_df)),
            max_iter=int(payload.get("max_iter", cls.max_iter)),
            class_weight=payload.get("class_weight"),
            solver=str(payload.get("solver", cls.solver)),
            n_jobs=payload.get("n_jobs"),
        )


def build_sklearn_pipeline(config: SklearnBaselineConfig) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    max_features=config.max_features,
                    ngram_range=config.ngram_range,
                    min_df=config.min_df,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=config.max_iter,
                    class_weight=config.class_weight,
                    solver=config.solver,
                    n_jobs=config.n_jobs,
                ),
            ),
        ]
    )


def predict_probabilities(model: Pipeline, texts: list[str]) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model does not support predict_proba.")
    return model.predict_proba(texts)


def save_sklearn_model(model: Pipeline, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_sklearn_model(path: str | Path) -> Pipeline:
    return joblib.load(path)
