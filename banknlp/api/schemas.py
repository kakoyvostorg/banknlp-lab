from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class BatchItem(BaseModel):
    text: str = Field(min_length=1)


class PredictBatchRequest(BaseModel):
    items: list[BatchItem] = Field(min_length=1, max_length=256)
    top_k: int = Field(default=3, ge=1, le=10)


class IntentScoreResponse(BaseModel):
    label: str
    score: float


class PredictResponse(BaseModel):
    intent: str
    confidence: float
    top_k: list[IntentScoreResponse]
    is_critical: bool
    is_uncertain: bool
    decision: Literal["accepted", "escalate"] | None = None
    latency_ms: float


class PredictBatchResponse(BaseModel):
    predictions: list[PredictResponse]
