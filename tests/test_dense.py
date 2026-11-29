"""Dense retriever tests with a fake encoder (no torch / model download needed)."""

import numpy as np
import pytest

from claimlens.data.schema import Document
from claimlens.retrieval.dense import DenseRetriever, top_k

VOCAB = ["aspirin", "heart", "vitamin", "infection", "sleep", "memory"]


def fake_encode(texts, show_progress=False):
    """Bag-of-words over a tiny vocabulary, L2-normalised."""
    emb = np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=np.float32) + 1e-3
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def _docs():
    return [
        Document(doc_id="1", title="Vitamin", sentences=["vitamin infection"], source="scifact"),
        Document(doc_id="2", title="Aspirin", sentences=["aspirin heart"], source="scifact"),
        Document(doc_id="3", title="Sleep", sentences=["sleep memory"], source="scifact"),
    ]


def test_top_k_sorted_and_capped():
    q = np.array([[1.0, 0.0]])
    d = np.array([[0.1, 0.0], [0.9, 0.0], [0.5, 0.0]])
    idx, scores = top_k(q, d, k=10)
    assert idx.tolist() == [[1, 2, 0]]
    assert scores[0].tolist() == pytest.approx([0.9, 0.5, 0.1])


def test_dense_search_with_fake_encoder(monkeypatch):
    r = DenseRetriever(cache_dir=None)
    monkeypatch.setattr(r, "_encode", fake_encode)
    r.index(_docs())
    (ranking,) = r.search(["does aspirin help the heart"], k=2)
    assert ranking[0][0] == "2"
    assert len(ranking) == 2


def test_dense_index_uses_cache(monkeypatch, tmp_path):
    calls = []

    def counting_encode(texts, show_progress=False):
        calls.append(len(texts))
        return fake_encode(texts)

    r1 = DenseRetriever(cache_dir=str(tmp_path))
    monkeypatch.setattr(r1, "_encode", counting_encode)
    r1.index(_docs())
    assert calls == [3]

    r2 = DenseRetriever(cache_dir=str(tmp_path))
    monkeypatch.setattr(r2, "_encode", counting_encode)
    r2.index(_docs())
    assert calls == [3]  # second index loaded from cache
    np.testing.assert_array_equal(r1.doc_emb, r2.doc_emb)


def test_cache_key_changes_with_model():
    docs = _docs()
    a = DenseRetriever(model_name="m1")._cache_key(docs)
    b = DenseRetriever(model_name="m2")._cache_key(docs)
    assert a != b
