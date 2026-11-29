import numpy as np
import pytest

from claimlens.retrieval.rationale import (
    CrossEncoderSentenceScorer,
    RationaleItem,
    build_scorer,
    rationale_metrics,
    select_top_k,
)

ITEMS = [
    RationaleItem("aspirin heart", "d1", ["sleep memory", "aspirin lowers heart risk", "other"]),
    RationaleItem("vitamin infection", "d2", ["vitamin d infection", "unrelated"]),
]


def test_select_top_k_returns_sorted_indices_and_caps():
    assert select_top_k([0.1, 0.9, 0.5], 2) == [1, 2]
    assert select_top_k([0.1, 0.9], 5) == [0, 1]
    assert select_top_k([1.0, 1.0, 0.0], 1) == [0]  # tie -> earlier sentence


def test_rationale_metrics():
    m = rationale_metrics(selected=[[1], [0, 1]], gold=[[1, 2], [0]])
    # tp = 1 + 1, selected = 3, gold = 3
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["hit_rate"] == 1.0
    assert m["full_recall_rate"] == 0.5  # first example misses sentence 2


def test_bm25_sentence_scorer_finds_matching_sentence():
    pytest.importorskip("bm25s")
    scores = build_scorer("bm25").score(ITEMS)
    assert [int(np.argmax(s)) for s in scores] == [1, 0]
    assert [len(s) for s in scores] == [3, 2]


def test_cross_encoder_sentence_scorer_with_fake_model(monkeypatch):
    scorer = CrossEncoderSentenceScorer(cache_dir=None)

    def fake_predict(pairs):
        return [float(sum(w in t for w in q.split())) for q, t in pairs]

    monkeypatch.setattr(scorer.scorer, "_predict", fake_predict)
    scores = scorer.score(ITEMS)
    assert [int(np.argmax(s)) for s in scores] == [1, 0]


def test_dense_sentence_scorer_with_fake_encoder(monkeypatch):
    scorer = build_scorer("dense")
    vocab = ["aspirin", "heart", "vitamin", "infection", "sleep"]

    def fake_encode(texts, show_progress=False):
        emb = np.array([[t.count(w) for w in vocab] for t in texts], dtype=np.float32) + 1e-3
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)

    monkeypatch.setattr(scorer.encoder, "_encode", fake_encode)
    scores = scorer.score(ITEMS)
    assert [int(np.argmax(s)) for s in scores] == [1, 0]


def test_build_scorer_rejects_unknown():
    with pytest.raises(ValueError):
        build_scorer("nope")
