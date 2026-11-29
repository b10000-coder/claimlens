"""Ranking metrics with binary relevance, averaged over queries."""

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def mrr_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def evaluate(
    rankings: Sequence[Sequence[str]],
    qrels: Sequence[set[str]],
    ks: Sequence[int] = (1, 3, 5, 10, 20, 50),
    ndcg_k: int = 10,
    mrr_k: int = 10,
) -> dict[str, float]:
    if len(rankings) != len(qrels):
        raise ValueError("rankings and qrels must have the same length")
    if any(not rel for rel in qrels):
        raise ValueError("every query needs at least one relevant document")

    n = len(rankings)
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = (
            sum(recall_at_k(r, q, k) for r, q in zip(rankings, qrels, strict=True)) / n
        )
        out[f"precision@{k}"] = (
            sum(precision_at_k(r, q, k) for r, q in zip(rankings, qrels, strict=True)) / n
        )
    out[f"ndcg@{ndcg_k}"] = (
        sum(ndcg_at_k(r, q, ndcg_k) for r, q in zip(rankings, qrels, strict=True)) / n
    )
    out[f"mrr@{mrr_k}"] = (
        sum(mrr_at_k(r, q, mrr_k) for r, q in zip(rankings, qrels, strict=True)) / n
    )
    return out
