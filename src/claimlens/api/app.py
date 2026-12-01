"""FastAPI app: POST /verify and a small human-review API.

Run (with the vLLM servers up, see configs/api.yaml):
    uv run uvicorn claimlens.api.app:app --port 8080

Endpoints are plain `def`: FastAPI runs them in a thread pool, which the pipeline needs
(the verifier drives its own asyncio loop per request).
"""

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from claimlens.pipeline.aggregate import ClaimLabel
from claimlens.pipeline.graph import Pipeline
from claimlens.pipeline.report import Report

MAX_CHARS = 4000


class VerifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    mode: Literal["claim", "answer"] = "claim"  # answer: split into atomic claims first


class ReviewDecision(BaseModel):
    label: ClaimLabel


def create_app(pipeline: Pipeline, info: dict | None = None) -> FastAPI:
    app = FastAPI(title="ClaimLens", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", **(info or {})}

    @app.post("/verify", response_model=Report)
    def verify(req: VerifyRequest) -> Report:
        if not req.text.strip():
            raise HTTPException(422, "text is empty")
        if req.mode == "answer" and pipeline.decomposer is None:
            raise HTTPException(400, "mode=answer needs a decomposer (none configured)")
        return pipeline.run(req.text, decompose=req.mode == "answer")

    @app.get("/reviews")
    def reviews() -> list[dict]:
        return pipeline.queue.pending() if pipeline.queue else []

    @app.post("/reviews/{review_id}")
    def resolve(review_id: int, decision: ReviewDecision) -> dict:
        if pipeline.queue is None:
            raise HTTPException(404, "no review queue")
        if not pipeline.queue.resolve(review_id, decision.label.value):
            raise HTTPException(404, f"no pending review {review_id}")
        return {"id": review_id, "label": decision.label.value}

    return app


def _from_env() -> FastAPI:
    from claimlens.api.build import build_pipeline

    pipeline, info = build_pipeline(Path(os.environ.get("CLAIMLENS_CONFIG", "configs/api.yaml")))
    return create_app(pipeline, info)


def __getattr__(name: str):  # `uvicorn claimlens.api.app:app` builds the real app lazily
    if name == "app":
        return _from_env()
    raise AttributeError(name)
