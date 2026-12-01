"""Build the production pipeline from configs/api.yaml (models, retrieval, calibration)."""

import json
import os
import threading
from pathlib import Path

import yaml

from claimlens.data.io import read_jsonl
from claimlens.data.schema import Document
from claimlens.pipeline.decompose import Decomposer
from claimlens.pipeline.graph import Pipeline, PipelineConfig
from claimlens.pipeline.review_queue import ReviewQueue
from claimlens.pipeline.verify import DocumentVerifier
from claimlens.retrieval.base import Ranking
from claimlens.retrieval.registry import build_retriever
from claimlens.verifier.client import LLMClient


class LockedRetriever:
    """Serialises searches: the API runs requests in a thread pool, the encoders are shared."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.name = inner.name
        self._lock = threading.Lock()

    def index(self, docs: list[Document]) -> None:
        self.inner.index(docs)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        with self._lock:
            return self.inner.search(queries, k)


def load_calibration(path: Path, coverage: float | None = None) -> tuple[float, float, float]:
    """(temperature, review threshold, coverage) from a calibrate.py --export file."""
    cal = json.loads(path.read_text())
    cov = coverage if coverage is not None else cal["default_coverage"]
    return cal["temperature"], cal["thresholds"][f"{cov:.2f}"], cov


def build_pipeline(cfg_path: Path) -> tuple[Pipeline, dict]:
    cfg = yaml.safe_load(cfg_path.read_text())
    # docker compose: the model servers are other containers, not localhost
    for key, env in (
        ("verifier", "CLAIMLENS_VERIFIER_URL"),
        ("decomposer", "CLAIMLENS_DECOMPOSER_URL"),
    ):
        if os.environ.get(env) and cfg.get(key):
            cfg[key]["base_url"] = os.environ[env]
    temperature, threshold, coverage = load_calibration(
        Path(cfg["calibration"]["file"]), cfg["calibration"].get("coverage")
    )
    corpus = {d.doc_id: d for d in read_jsonl(Path(cfg["corpus"]), Document)}
    rcfg = yaml.safe_load(Path(cfg["retrieval"]["config"]).read_text())
    name = cfg["retrieval"]["name"]
    retriever = LockedRetriever(build_retriever(name, rcfg["retrievers"][name]))
    retriever.index(list(corpus.values()))
    decomposer = Decomposer(**cfg["decomposer"]) if cfg.get("decomposer") else None
    pipeline = Pipeline(
        retriever=retriever,
        corpus=corpus,
        verifier=DocumentVerifier(LLMClient(**cfg["verifier"]), temperature),
        decomposer=decomposer,
        queue=ReviewQueue(cfg.get("review_queue", "outputs/review_queue.sqlite")),
        config=PipelineConfig(**cfg.get("pipeline", {}), review_threshold=threshold),
    )
    info = {
        "verifier": cfg["verifier"]["model"],
        "decomposer": cfg["decomposer"]["model"] if decomposer else None,
        "retriever": name,
        "corpus_size": len(corpus),
        "calibration_temperature": temperature,
        "review_threshold": threshold,
        "coverage_target": coverage,
    }
    return pipeline, info
