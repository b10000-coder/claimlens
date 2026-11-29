"""Reranker tests with a fake cross-encoder (no torch / model download needed)."""

from claimlens.data.schema import Document
from claimlens.retrieval.rerank import CrossEncoderScorer, RerankRetriever, ScoreCache


class FakeFirstStage:
    def __init__(self, ranking):
        self.ranking = ranking

    def index(self, docs):
        pass

    def search(self, queries, k):
        return [self.ranking[:k] for _ in queries]


def fake_predict_factory(calls):
    def fake_predict(pairs):
        calls.append(len(pairs))
        # score = number of query words found in the text
        return [float(sum(w in t.lower() for w in q.lower().split())) for q, t in pairs]

    return fake_predict


DOCS = [
    Document(doc_id="a", title="Sleep", sentences=["sleep memory"], source="scifact"),
    Document(doc_id="b", title="Aspirin", sentences=["aspirin heart attack"], source="scifact"),
    Document(doc_id="c", title="Other", sentences=["unrelated"], source="scifact"),
]


def test_rerank_reorders_head_and_keeps_tail(monkeypatch):
    calls = []
    scorer = CrossEncoderScorer(cache_dir=None)
    monkeypatch.setattr(scorer, "_predict", fake_predict_factory(calls))
    first = FakeFirstStage([("a", 3.0), ("b", 2.0), ("c", 1.0)])
    r = RerankRetriever(first, scorer, rerank_depth=2)
    r.index(DOCS)

    (ranking,) = r.search(["aspirin heart"], k=3)
    assert [d for d, _ in ranking] == ["b", "a", "c"]  # head reranked, tail kept
    assert calls == [2]  # only rerank_depth pairs scored


def test_scorer_cache_avoids_rescoring_and_persists(monkeypatch, tmp_path):
    calls = []
    s1 = CrossEncoderScorer(cache_dir=str(tmp_path), chunk_size=1)
    monkeypatch.setattr(s1, "_predict", fake_predict_factory(calls))
    items = [("q one", "a", "text one"), ("q one", "b", "text two")]
    first = s1.score(items)
    assert calls == [1, 1]  # chunked

    s2 = CrossEncoderScorer(cache_dir=str(tmp_path))
    monkeypatch.setattr(s2, "_predict", fake_predict_factory(calls))
    assert s2.score(items) == first
    assert calls == [1, 1]  # all from disk


def test_scorer_dedupes_identical_pairs(monkeypatch):
    calls = []
    s = CrossEncoderScorer(cache_dir=None)
    monkeypatch.setattr(s, "_predict", fake_predict_factory(calls))
    scores = s.score([("q", "a", "t"), ("q", "a", "t")])
    assert calls == [1]
    assert scores[0] == scores[1]


def test_score_cache_roundtrip(tmp_path):
    path = tmp_path / "c.json"
    ScoreCache(path).update({"k": 1.5})
    assert ScoreCache(path).get("k") == 1.5
