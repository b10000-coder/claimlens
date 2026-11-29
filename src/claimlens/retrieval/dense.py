"""Dense retrieval with a sentence-transformers bi-encoder (default: bge-m3).

Embeddings are L2-normalised, so cosine similarity is a dot product. With a few
thousand documents exact search in numpy is fast enough; no vector DB needed.
Document embeddings are cached on disk, keyed by model, settings and doc ids.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from claimlens.data.schema import Document
from claimlens.retrieval.base import Ranking, doc_text


def top_k(query_emb: np.ndarray, doc_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k by dot product. Returns (indices, scores), each (n_queries, k), best first."""
    k = min(k, doc_emb.shape[0])
    scores = query_emb @ doc_emb.T
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "auto",
        batch_size: int = 16,
        max_seq_length: int = 512,
        query_prefix: str = "",
        doc_prefix: str = "",
        cache_dir: str | None = "data/cache/embeddings",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._model = None
        self.doc_ids: list[str] = []
        self.doc_emb: np.ndarray | None = None

    # -- encoding -----------------------------------------------------------
    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=resolve_device(self.device))
            self._model.max_seq_length = self.max_seq_length
        return self._model

    def _encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        emb = self._load_model().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return emb.astype(np.float32)

    # -- cache --------------------------------------------------------------
    def _cache_key(self, docs: list[Document]) -> str:
        payload = json.dumps(
            {
                "model": self.model_name,
                "max_seq_length": self.max_seq_length,
                "doc_prefix": self.doc_prefix,
                "doc_ids": [d.doc_id for d in docs],
            }
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _cache_path(self, docs: list[Document]) -> Path | None:
        if self.cache_dir is None:
            return None
        slug = self.model_name.replace("/", "__")
        return self.cache_dir / f"{slug}-{self._cache_key(docs)}.npy"

    # -- Retriever API --------------------------------------------------------
    def index(self, docs: list[Document]) -> None:
        self.doc_ids = [d.doc_id for d in docs]
        path = self._cache_path(docs)
        if path is not None and path.exists():
            self.doc_emb = np.load(path)
            return
        texts = [self.doc_prefix + doc_text(d) for d in docs]
        self.doc_emb = self._encode(texts, show_progress=True)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.doc_emb)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        if self.doc_emb is None:
            raise RuntimeError("call index() first")
        q_emb = self._encode([self.query_prefix + q for q in queries])
        idx, scores = top_k(q_emb, self.doc_emb, k)
        return [
            [(self.doc_ids[i], float(s)) for i, s in zip(row_i, row_s, strict=True)]
            for row_i, row_s in zip(idx, scores, strict=True)
        ]
