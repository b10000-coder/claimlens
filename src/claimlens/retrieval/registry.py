"""Build retrievers from config."""

from typing import Any

from claimlens.retrieval.base import Retriever


def build_retriever(name: str, params: dict[str, Any] | None = None) -> Retriever:
    params = params or {}
    if name == "bm25":
        from claimlens.retrieval.bm25 import BM25Retriever

        return BM25Retriever(**params)
    if name == "dense":
        from claimlens.retrieval.dense import DenseRetriever

        return DenseRetriever(**params)
    raise ValueError(f"unknown retriever: {name}")
