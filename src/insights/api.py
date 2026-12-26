"""Serving API.

    uvicorn insights.api:app --port 8000
    POST /predict            {"texts": ["..."]}  -> per-text emotions + scores
    GET  /insights/trend     ?emotion=anger      -> daily volume, 7-day moving avg, WoW change
    GET  /insights/spikes    ?z_min=3            -> anomalous (day, emotion) pairs
    GET  /insights/negative-topics               -> topics most tied to negative emotions
    GET  /health, /metrics
"""
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from .config import DB_URL, MODEL_DIR, NEGATIVE_EMOTIONS
from .data import clean_text
from .db import get_engine, init_db
from .queries import latest_run_id, run_query
from .registry import load_model

MAX_BATCH = 64
Text = Annotated[str, StringConstraints(min_length=1, max_length=5000)]


class PredictRequest(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=MAX_BATCH)


class EmotionScore(BaseModel):
    label: str
    score: float


class PredictionItem(BaseModel):
    emotions: list[EmotionScore]
    scores: dict[str, float]


class PredictResponse(BaseModel):
    predictions: list[PredictionItem]
    model_backend: str
    latency_ms: float


def _records(df: pd.DataFrame) -> list:
    """DataFrame -> JSON-safe records (NaN becomes null)."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def create_app(model_dir=None, db_url=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = load_model(model_dir or MODEL_DIR)
        app.state.engine = get_engine(db_url or DB_URL)
        init_db(app.state.engine)
        app.state.stats = {"requests": 0, "documents": 0, "total_ms": 0.0}
        app.state.lock = threading.Lock()
        yield

    app = FastAPI(title="Insights Engine", version="0.1.0", lifespan=lifespan)

    def run_id_or_404(request: Request, run_id: Optional[str]) -> str:
        rid = run_id or latest_run_id(request.app.state.engine)
        if rid is None:
            raise HTTPException(404, "No pipeline run found yet. Run `python -m insights.pipeline` first.")
        return rid

    @app.get("/health")
    def health(request: Request):
        m = request.app.state.model
        return {"status": "ok", "backend": m.backend, "n_labels": len(m.labels)}

    @app.get("/metrics")
    def metrics(request: Request):
        s = request.app.state.stats
        avg = s["total_ms"] / s["requests"] if s["requests"] else 0.0
        return {"requests": s["requests"], "documents": s["documents"], "avg_latency_ms": round(avg, 2)}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request):
        # Plain `def` on purpose: FastAPI runs it in a worker thread, so CPU-bound inference
        # does not block the event loop.
        t = time.perf_counter()
        model = request.app.state.model
        preds = model.predict([clean_text(x) for x in req.texts])
        ms = (time.perf_counter() - t) * 1000
        with request.app.state.lock:
            st = request.app.state.stats
            st["requests"] += 1
            st["documents"] += len(req.texts)
            st["total_ms"] += ms
        return {"predictions": preds, "model_backend": model.backend, "latency_ms": round(ms, 2)}

    @app.get("/insights/trend")
    def trend(request: Request, emotion: str, run_id: Optional[str] = None):
        rid = run_id_or_404(request, run_id)
        return _records(run_query(request.app.state.engine, "emotion_trend_7d", run_id=rid, emotion=emotion))

    @app.get("/insights/spikes")
    def spikes(request: Request, z_min: float = 3.0, limit: int = 10, run_id: Optional[str] = None):
        rid = run_id_or_404(request, run_id)
        return _records(run_query(request.app.state.engine, "emotion_spikes", run_id=rid, z_min=z_min, limit=limit))

    @app.get("/insights/negative-topics")
    def negative_topics(request: Request, min_docs: int = 20, run_id: Optional[str] = None):
        rid = run_id_or_404(request, run_id)
        return _records(run_query(request.app.state.engine, "negative_driver_topics",
                                  run_id=rid, neg=list(NEGATIVE_EMOTIONS), min_docs=min_docs))

    return app


app = create_app()
