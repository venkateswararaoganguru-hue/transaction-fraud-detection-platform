"""FastAPI scoring service.

The model is trained on synthetic data at first use (rows configurable via
``FRAUD_TRAIN_ROWS``) so the service runs anywhere with no artifact download.
In production this process would instead load a versioned, registry-promoted
artifact; the request/response contract would stay the same.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from fraud_platform.model import FraudModel, train_model

app = FastAPI(
    title="Transaction Fraud Detection Platform",
    description="Synthetic-data portfolio service: supervised + anomaly "
    "fraud scoring with occlusion explanations.",
    version="0.1.0",
)


class Transaction(BaseModel):
    amount: float = Field(ge=0, le=1_000_000, examples=[249.99])
    hour: int = Field(ge=0, le=23, examples=[2])
    txns_last_hour: int = Field(ge=0, le=500, examples=[6])
    txns_last_24h: int = Field(ge=0, le=2000, examples=[18])
    beneficiary_risk: float = Field(ge=0.0, le=1.0, examples=[0.85])
    account_age_days: int = Field(ge=1, le=36_500, examples=[45])
    channel: Literal["online", "mobile", "atm", "branch"] = "online"
    is_new_beneficiary: bool = True


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=100)


@lru_cache(maxsize=1)
def get_model() -> FraudModel:
    rows = int(os.environ.get("FRAUD_TRAIN_ROWS", "20000"))
    return train_model(n_rows=rows, seed=42)


@app.get("/health")
def health() -> dict:
    model = get_model()
    return {
        "status": "ok",
        "model_trained": True,
        "data": "synthetic",
        "threshold": round(float(model.threshold), 4),
    }


@app.post("/score")
def score(transaction: Transaction) -> dict:
    return get_model().score_one(transaction.model_dump())


@app.post("/score/batch")
def score_batch(request: BatchRequest) -> dict:
    model = get_model()
    results = [model.score_one(txn.model_dump()) for txn in request.transactions]
    return {"count": len(results), "results": results}
