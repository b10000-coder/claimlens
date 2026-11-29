"""Second-stage reranking with a cross-encoder (default: bge-reranker-v2-m3).

A cross-encoder reads (claim, document) together and outputs a relevance score.
Much more accurate than a bi-encoder, much slower, so it only rescores the top
`rerank_depth` candidates of a first-stage retriever. Documents below that depth
keep their first-stage order, so deep recall is unchanged.

Pair scores are cached on disk and saved after every chunk, so a long first run
on a laptop can be interrupted and resumed.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from claimlens.data.schema import Document
from claimlens.retrieval.base import Ranking, Retriever, doc_text
from claimlens.retrieval.dense import resolve_device


class ScoreCache:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.scores: dict[str, float] = {}
        if path is not None and path.exists():
            self.scores = json.loads(path.read_text())

    def get(self, key: str) -> float | None:
        return self.scores.get(key)

    def update(self, items: dict[str, float]) -> None:
        self.scores.update(items)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.scores))


class CrossEncoderScorer:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        chunk_size: int = 256,
        cache_dir: str | None = "data/cache/rerank",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.chunk_size = chunk_size
        slug = model_name.replace("/", "__")
        self.cache = ScoreCache(
            Path(cache_dir) / f"{slug}-{max_length}.json" if cache_dir else None
        )
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name, max_length=self.max_length, device=resolve_device(self.device)
            )
        return self._model

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = self._load_model().predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]

    def key(self, query: str, item_id: str) -> str:
        raw = f"{self.model_name}|{self.max_length}|{query}|{item_id}"
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def score(
        self,
        items: list[tuple[str, str, str]],
        progress: Callable[[int, int], None] | None = None,
    ) -> list[float]:
        """items: (query, item_id, text). Returns one score per item, using the cache."""
        keys = [self.key(q, i) for q, i, _ in items]
        todo = [(k, (q, t)) for k, (q, _, t) in zip(keys, items, strict=True)]
        todo = [(k, pair) for k, pair in todo if self.cache.get(k) is None]
        todo = list(dict(todo).items())  # dedupe identical pairs

        for start in range(0, len(todo), self.chunk_size):
            chunk = todo[start : start + self.chunk_size]
            scores = self._predict([pair for _, pair in chunk])
            self.cache.update({k: s for (k, _), s in zip(chunk, scores, strict=True)})
            if progress:
                progress(min(start + self.chunk_size, len(todo)), len(todo))

        return [self.cache.get(k) for k in keys]  # type: ignore[misc]


class RerankRetriever:
    name = "rerank"

    def __init__(
        self, first_stage: Retriever, scorer: CrossEncoderScorer, rerank_depth: int = 20
    ) -> None:
        self.first_stage = first_stage
        self.scorer = scorer
        self.rerank_depth = rerank_depth
        self.docs: dict[str, Document] = {}

    def index(self, docs: list[Document]) -> None:
        self.docs = {d.doc_id: d for d in docs}
        self.first_stage.index(docs)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        candidates = self.first_stage.search(queries, max(k, self.rerank_depth))
        items = [
            (q, doc_id, doc_text(self.docs[doc_id]))
            for q, ranking in zip(queries, candidates, strict=True)
            for doc_id, _ in ranking[: self.rerank_depth]
        ]
        scores = iter(self.scorer.score(items, progress=_print_progress))

        results = []
        for ranking in candidates:
            head = [(doc_id, next(scores)) for doc_id, _ in ranking[: self.rerank_depth]]
            head.sort(key=lambda x: -x[1])
            results.append((head + ranking[self.rerank_depth :])[:k])
        return results


def _print_progress(done: int, total: int) -> None:
    print(f"\r  reranking pairs: {done}/{total}", end="" if done < total else "\n", flush=True)
