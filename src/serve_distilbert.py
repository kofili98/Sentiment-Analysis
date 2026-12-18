"""Step 6A: FastAPI inference server for the fine-tuned DistilBERT classifier.

Run locally or on a GPU VM:
    MODEL_DIR=results/distilbert/seed_42_len_256/best_model \
    uvicorn src.serve_distilbert:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


STATE: dict[str, Any] = {}


class PredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)
    max_length: int = Field(default=256, ge=32, le=512)


class PredictionItem(BaseModel):
    label: str
    positive_prob: float


class PredictResponse(BaseModel):
    predictions: list[PredictionItem]
    latency_ms: float
    device: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_dir = os.environ.get(
        "MODEL_DIR", "results/distilbert/seed_42_len_256/best_model"
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    if device == "cuda":
        model = model.half()
    model.to(device)
    model.eval()

    STATE["tokenizer"] = tokenizer
    STATE["model"] = model
    STATE["device"] = device
    STATE["model_dir"] = model_dir
    yield
    STATE.clear()


app = FastAPI(
    title="DistilBERT IMDB Sentiment API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": STATE.get("device", "uninitialized"),
        "model_dir": STATE.get("model_dir", ""),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    tokenizer = STATE["tokenizer"]
    model = STATE["model"]
    device = STATE["device"]

    t0 = time.perf_counter()
    inputs = tokenizer(
        req.texts,
        padding=True,
        truncation=True,
        max_length=req.max_length,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()

    latency_ms = (time.perf_counter() - t0) * 1000.0
    items = [
        PredictionItem(
            label="positive" if p >= 0.5 else "negative",
            positive_prob=round(float(p), 4),
        )
        for p in probs
    ]
    return PredictResponse(
        predictions=items,
        latency_ms=round(latency_ms, 2),
        device=device,
    )
