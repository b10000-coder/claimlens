"""Hybrid retrieval with Reciprocal Rank Fusion (RRF).

RRF score(d) = sum_i w_i / (k + rank_i(d)), rank starting at 1.
It only uses ranks, so it needs no score normalisation between BM25 (unbounded)
and cosine similarity ([-1, 1]). k=60 is the value from the original paper
(Cormack et al., 2009) and a common default.
"""

from collections import defaultdict
from collections.abc import Sequence

from claimlens.data.schema import Document
from claimlens.retrieval.base import Ranking, Retriever


def rrf_fuse(
    rankings: Sequence[Ranking],
    k: int = 60,
    weights: Sequence[float] | None = None,
    depth: int | None = None,
) -> Ranking:
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] += w / (k + rank)
    fused = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return fused[:depth] if depth else fused


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        components: Sequence[Retriever],
        rrf_k: int = 60,
        weights: Sequence[float] | None = None,
        candidate_depth: int = 100,
    ) -> None:
        if not components:
            raise ValueError("hybrid needs at least one component retriever")
        self.components = list(components)
        self.rrf_k = rrf_k
        self.weights = list(weights) if weights else None
        self.candidate_depth = candidate_depth

    def index(self, docs: list[Document]) -> None:
        for retriever in self.components:
            retriever.index(docs)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        depth = max(k, self.candidate_depth)
        per_component = [r.search(queries, depth) for r in self.components]
        return [
            rrf_fuse([rankings[i] for rankings in per_component], self.rrf_k, self.weights, k)
            for i in range(len(queries))
        ]
