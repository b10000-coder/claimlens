import pytest

from claimlens.retrieval.hybrid import HybridRetriever, rrf_fuse
from claimlens.retrieval.registry import build_retriever


def test_rrf_rewards_agreement():
    a = [("x", 9.0), ("y", 5.0), ("z", 1.0)]
    b = [("y", 0.9), ("z", 0.8), ("x", 0.1)]
    fused = rrf_fuse([a, b], k=60)
    # y is rank 2 and 1 -> best combined; x is 1 and 3; z is 3 and 2
    assert [d for d, _ in fused] == ["y", "x", "z"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_includes_docs_from_either_list_and_respects_depth():
    fused = rrf_fuse([[("a", 1.0)], [("b", 1.0)]], k=60, depth=1)
    assert len(fused) == 1
    assert {d for d, _ in rrf_fuse([[("a", 1.0)], [("b", 1.0)]])} == {"a", "b"}


def test_rrf_weights():
    a = [("x", 1.0), ("y", 0.5)]
    b = [("y", 1.0), ("x", 0.5)]
    assert rrf_fuse([a, b], weights=[2.0, 1.0])[0][0] == "x"
    assert rrf_fuse([a, b], weights=[1.0, 2.0])[0][0] == "y"
    with pytest.raises(ValueError):
        rrf_fuse([a, b], weights=[1.0])


class FakeRetriever:
    def __init__(self, ranking):
        self.ranking = ranking
        self.indexed = False

    def index(self, docs):
        self.indexed = True

    def search(self, queries, k):
        return [self.ranking[:k] for _ in queries]


def test_hybrid_fuses_components():
    a = FakeRetriever([("x", 1.0), ("y", 0.5)])
    b = FakeRetriever([("y", 1.0), ("z", 0.5)])
    h = HybridRetriever([a, b])
    h.index([])
    assert a.indexed and b.indexed
    (ranking,) = h.search(["q"], k=2)
    assert ranking[0][0] == "y"
    assert len(ranking) == 2


def test_registry_builds_nested_hybrid():
    pytest.importorskip("bm25s")
    h = build_retriever(
        "hybrid", {"components": {"bm25": {}, "bm25_nostem": {"type": "bm25", "stem": False}}}
    )
    assert isinstance(h, HybridRetriever)
    assert len(h.components) == 2


def test_registry_rejects_unknown():
    with pytest.raises(ValueError):
        build_retriever("nope")
