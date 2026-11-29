import math

import pytest

from claimlens.data.schema import Document
from claimlens.retrieval.metrics import (
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

RANKED = ["a", "b", "c", "d"]


def test_recall_and_precision():
    assert recall_at_k(RANKED, {"b", "x"}, 2) == 0.5
    assert precision_at_k(RANKED, {"b", "x"}, 2) == 0.5
    assert recall_at_k(RANKED, {"d"}, 3) == 0.0


def test_mrr():
    assert mrr_at_k(RANKED, {"c"}, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(RANKED, {"c"}, 2) == 0.0


def test_ndcg():
    assert ndcg_at_k(RANKED, {"a"}, 10) == 1.0
    # single relevant doc at rank 2 -> 1/log2(3)
    assert ndcg_at_k(RANKED, {"b"}, 10) == pytest.approx(1 / math.log2(3))
    # two relevant at ranks 1 and 3 vs ideal ranks 1 and 2
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"a", "c"}, 10) == pytest.approx(expected)


def test_evaluate_averages_over_queries():
    m = evaluate([RANKED, RANKED], [{"a"}, {"z"}], ks=(1,))
    assert m["recall@1"] == 0.5
    assert m["ndcg@10"] == 0.5


def test_evaluate_rejects_empty_qrels():
    with pytest.raises(ValueError):
        evaluate([RANKED], [set()])


def test_bm25_ranks_lexical_match_first():
    pytest.importorskip("bm25s")
    from claimlens.retrieval.bm25 import BM25Retriever

    docs = [
        Document(
            doc_id="1",
            title="Vitamin D",
            sentences=["Vitamin D reduces infections."],
            source="scifact",
        ),
        Document(
            doc_id="2",
            title="Aspirin",
            sentences=["Aspirin lowers heart attack risk."],
            source="scifact",
        ),
        Document(doc_id="3", title="Sleep", sentences=["Sleep improves memory."], source="scifact"),
    ]
    r = BM25Retriever()
    r.index(docs)
    (ranking,) = r.search(["does aspirin prevent heart attacks"], k=10)
    assert ranking[0][0] == "2"
    assert len(ranking) == 3  # k capped at corpus size
