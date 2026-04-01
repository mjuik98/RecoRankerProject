from __future__ import annotations

import os
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from reco_ranker.serving import load_recommender


ARTIFACT_PATH = Path(os.getenv("RECO_ARTIFACT_PATH", "artifacts/recommender.joblib"))

app = FastAPI(
    title="Recommendation Ranking System",
    description="Leakage-safe 2-stage recommendation demo API built for AI engineer portfolio.",
    version="2.0.0",
)


class SeedRequest(BaseModel):
    movie_ids: list[int] = Field(..., description="사용자가 좋아한 seed movie id 목록")
    top_k: int = Field(10, ge=1, le=50)


class SeedExplainRequest(BaseModel):
    movie_ids: list[int] = Field(..., description="사용자가 좋아한 seed movie id 목록")
    movie_id: int = Field(..., description="설명할 candidate movie id")


class MonitoringState:
    def __init__(self, max_samples: int = 500) -> None:
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.request_count = 0
        self.path_counts: defaultdict[str, int] = defaultdict(int)
        self.status_counts: defaultdict[str, int] = defaultdict(int)
        self.latency_samples_ms: deque[float] = deque(maxlen=max_samples)

    def record(self, path: str, status_code: int, latency_ms: float) -> None:
        with self.lock:
            self.request_count += 1
            self.path_counts[path] += 1
            self.status_counts[str(status_code)] += 1
            self.latency_samples_ms.append(float(latency_ms))

    def snapshot(self) -> dict[str, object]:
        with self.lock:
            samples = list(self.latency_samples_ms)
            avg_latency_ms = sum(samples) / len(samples) if samples else 0.0
            p95_latency_ms = 0.0
            if samples:
                samples_sorted = sorted(samples)
                index = max(0, min(len(samples_sorted) - 1, int(round((len(samples_sorted) - 1) * 0.95))))
                p95_latency_ms = float(samples_sorted[index])
            return {
                "uptimeSeconds": float(time.time() - self.started_at),
                "requestCount": int(self.request_count),
                "avgLatencyMs": float(avg_latency_ms),
                "p95LatencyMs": float(p95_latency_ms),
                "pathCounts": dict(sorted(self.path_counts.items())),
                "statusCounts": dict(sorted(self.status_counts.items())),
            }


MONITORING = MonitoringState()


@lru_cache(maxsize=1)
def get_system():
    return load_recommender(ARTIFACT_PATH)


@app.middleware("http")
async def request_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        MONITORING.record(request.url.path, 500, latency_ms)
        return JSONResponse(
            status_code=500,
            content={
                "detail": str(exc),
                "requestId": request_id,
            },
            headers={
                "X-Request-ID": request_id,
                "X-Response-Time-Ms": f"{latency_ms:.2f}",
            },
        )

    latency_ms = (time.perf_counter() - started) * 1000.0
    MONITORING.record(request.url.path, response.status_code, latency_ms)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = f"{latency_ms:.2f}"
    return response


@app.get("/health")
def health():
    system = get_system()
    return {
        "status": "ok",
        "artifactPath": str(ARTIFACT_PATH),
        "artifactMetadata": system.artifact_metadata,
    }


@app.get("/metrics")
def metrics():
    system = get_system()
    return {
        "datasetSummary": system.dataset_summary,
        "config": system.config,
        "metrics": system.metrics,
        "baselineMetrics": system.baseline_metrics,
        "trainHistory": system.train_history,
        "artifactMetadata": system.artifact_metadata,
    }


@app.get("/monitoring")
def monitoring():
    return MONITORING.snapshot()


@app.get("/users/{user_id}/recommendations")
def recommend_for_user(user_id: int, top_k: int = 10):
    system = get_system()
    if top_k < 1 or top_k > 50:
        raise HTTPException(status_code=400, detail="top_k 는 1~50 사이여야 합니다.")
    return system.recommend_for_user(user_id=user_id, top_k=top_k)


@app.get("/users/{user_id}/recommendations/{movie_id}/explanation")
def explain_for_user(user_id: int, movie_id: int):
    system = get_system()
    try:
        return system.explain_for_user(user_id=user_id, movie_id=movie_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/seed/recommendations")
def recommend_for_seed_items(request: SeedRequest):
    system = get_system()
    if not request.movie_ids:
        raise HTTPException(status_code=400, detail="movie_ids 는 비어 있을 수 없습니다.")
    return system.recommend_for_seed_items(seed_movie_ids=request.movie_ids, top_k=request.top_k)


@app.post("/seed/explanation")
def explain_for_seed_items(request: SeedExplainRequest):
    system = get_system()
    if not request.movie_ids:
        raise HTTPException(status_code=400, detail="movie_ids 는 비어 있을 수 없습니다.")
    try:
        return system.explain_for_seed_items(seed_movie_ids=request.movie_ids, movie_id=request.movie_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
