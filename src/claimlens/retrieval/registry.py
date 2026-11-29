"""Build retrievers from config."""

from typing import Any

from claimlens.retrieval.base import Retriever


def build_retriever(name: str, params: dict[str, Any] | None = None) -> Retriever:
    params = dict(params or {})
    kind = params.pop("type", name)  # allows several configs of the same kind
    if kind == "bm25":
        from claimlens.retrieval.bm25 import BM25Retriever

        return BM25Retriever(**params)
    if kind == "dense":
        from claimlens.retrieval.dense import DenseRetriever

        return DenseRetriever(**params)
    if kind == "hybrid":
        from claimlens.retrieval.hybrid import HybridRetriever

        sub = params.pop("components")
        components = [build_retriever(n, p) for n, p in sub.items()]
        return HybridRetriever(components, **params)
    raise ValueError(f"unknown retriever: {kind}")
