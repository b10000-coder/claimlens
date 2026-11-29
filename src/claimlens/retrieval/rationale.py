"""Sentence-level rationale selection: which sentences of a document support the verdict.

All scorers share one batch API:
    score(items) -> one list of sentence scores per item
where an item is (claim, doc_id, sentences). Selection is top-k by score.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple, Protocol

import numpy as np


class RationaleItem(NamedTuple):
    claim: str
    doc_id: str
    sentences: list[str]


class SentenceScorer(Protocol):
    def score(self, items: Sequence[RationaleItem]) -> list[list[float]]: ...


class BM25SentenceScorer:
    """BM25 over the sentences of each document (one tiny index per document)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, stem: bool = True) -> None:
        import Stemmer

        self.k1, self.b = k1, b
        self.stemmer = Stemmer.Stemmer("english") if stem else None

    def _tok(self, texts: list[str]) -> list[list[str]]:
        import bm25s

        return bm25s.tokenize(
            texts, stopwords="en", stemmer=self.stemmer, show_progress=False, return_ids=False
        )

    def score(self, items: Sequence[RationaleItem]) -> list[list[float]]:
        import bm25s

        out = []
        for item in items:
            model = bm25s.BM25(k1=self.k1, b=self.b)
            model.index(self._tok(item.sentences), show_progress=False)
            (query,) = self._tok([item.claim])
            out.append([float(s) for s in model.get_scores(query)])
        return out


class DenseSentenceScorer:
    """Cosine similarity between claim and sentence embeddings (bi-encoder)."""

    def __init__(self, **dense_params: Any) -> None:
        from claimlens.retrieval.dense import DenseRetriever

        self.encoder = DenseRetriever(cache_dir=None, **dense_params)

    def score(self, items: Sequence[RationaleItem]) -> list[list[float]]:
        flat = [s for item in items for s in item.sentences]
        sent_emb = self.encoder._encode(flat)
        claim_emb = self.encoder._encode([item.claim for item in items])
        out, start = [], 0
        for item, c in zip(items, claim_emb, strict=True):
            end = start + len(item.sentences)
            out.append([float(x) for x in sent_emb[start:end] @ c])
            start = end
        return out


class CrossEncoderSentenceScorer:
    """Cross-encoder relevance per (claim, sentence); scores are cached on disk."""

    def __init__(self, **scorer_params: Any) -> None:
        from claimlens.retrieval.rerank import CrossEncoderScorer

        self.scorer = CrossEncoderScorer(**scorer_params)

    def score(self, items: Sequence[RationaleItem]) -> list[list[float]]:
        from claimlens.retrieval.rerank import _print_progress

        flat = [
            (item.claim, f"{item.doc_id}#{i}", sent)
            for item in items
            for i, sent in enumerate(item.sentences)
        ]
        scores = iter(self.scorer.score(flat, progress=_print_progress))
        return [[next(scores) for _ in item.sentences] for item in items]


def build_scorer(name: str, params: dict[str, Any] | None = None) -> SentenceScorer:
    params = dict(params or {})
    kind = params.pop("type", name)
    if kind == "bm25":
        return BM25SentenceScorer(**params)
    if kind == "dense":
        return DenseSentenceScorer(**params)
    if kind == "cross_encoder":
        return CrossEncoderSentenceScorer(**params)
    raise ValueError(f"unknown sentence scorer: {kind}")


def select_top_k(scores: Sequence[float], k: int) -> list[int]:
    """Indices of the k highest-scoring sentences (ties broken by position)."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return sorted(int(i) for i in order[:k])


def rationale_metrics(
    selected: Sequence[Sequence[int]], gold: Sequence[Sequence[int]]
) -> dict[str, float]:
    """Micro precision/recall/F1 over sentences, plus per-example hit and full-recall rates."""
    if len(selected) != len(gold):
        raise ValueError("selected and gold must have the same length")
    tp = sum(len(set(s) & set(g)) for s, g in zip(selected, gold, strict=True))
    n_sel = sum(len(s) for s in selected)
    n_gold = sum(len(g) for g in gold)
    p = tp / n_sel if n_sel else 0.0
    r = tp / n_gold if n_gold else 0.0
    n = len(gold)
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        # at least one gold sentence selected
        "hit_rate": sum(bool(set(s) & set(g)) for s, g in zip(selected, gold, strict=True)) / n,
        # every gold sentence selected
        "full_recall_rate": sum(set(g) <= set(s) for s, g in zip(selected, gold, strict=True)) / n,
    }
