"""Sparse retrieval with BM25 (bm25s)."""

import bm25s
import Stemmer

from claimlens.data.schema import Document
from claimlens.retrieval.base import Ranking, doc_text


class BM25Retriever:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75, stem: bool = True) -> None:
        self.k1, self.b = k1, b
        self.stemmer = Stemmer.Stemmer("english") if stem else None
        self.doc_ids: list[str] = []
        self.model: bm25s.BM25 | None = None

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def index(self, docs: list[Document]) -> None:
        self.doc_ids = [d.doc_id for d in docs]
        self.model = bm25s.BM25(k1=self.k1, b=self.b)
        self.model.index(self._tokenize([doc_text(d) for d in docs]), show_progress=False)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        if self.model is None:
            raise RuntimeError("call index() first")
        k = min(k, len(self.doc_ids))
        idx, scores = self.model.retrieve(self._tokenize(queries), k=k, show_progress=False)
        return [
            [(self.doc_ids[i], float(s)) for i, s in zip(row_idx, row_scores, strict=True)]
            for row_idx, row_scores in zip(idx, scores, strict=True)
        ]
