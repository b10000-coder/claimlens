import json

import pytest
from pydantic import ValidationError

from claimlens.data import healthver, scifact
from claimlens.data.schema import Label, VerificationExample


@pytest.fixture
def scifact_dir(tmp_path):
    corpus = [
        {"doc_id": 1, "title": "A", "abstract": ["s0", "s1", "s2"], "structured": False},
        {"doc_id": 2, "title": "B", "abstract": ["t0", "t1"], "structured": False},
        {"doc_id": 3, "title": "C", "abstract": ["u0"], "structured": False},
    ]
    train = [
        # SUPPORTS on doc 1, cited doc 3 has no rationale -> NEI
        {
            "id": 10,
            "claim": "claim ten",
            "evidence": {"1": [{"sentences": [2, 0], "label": "SUPPORT"}]},
            "cited_doc_ids": [1, 3],
        },
        # NEI-only claim
        {"id": 11, "claim": "claim eleven", "evidence": {}, "cited_doc_ids": [2]},
    ]
    dev = [
        {
            "id": 20,
            "claim": "claim twenty",
            "evidence": {"2": [{"sentences": [1], "label": "CONTRADICT"}]},
            "cited_doc_ids": [2],
        }
    ]
    for name, rows in [("corpus", corpus), ("claims_train", train), ("claims_dev", dev)]:
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return tmp_path


@pytest.fixture
def healthver_dir(tmp_path):
    (tmp_path / "data").mkdir()
    header = "id,evidence,claim,label,topic_ip,question\n"
    rows = {
        "train": '1,"Evidence one.",Claim one ,Supports,5,q?\n2,"Ev two.",Claim two,Neutral,6,q?\n',
        "dev": '3,"Ev three.",Claim three,Refutes,7,q?\n',
        "test": '4,"Ev four.",Claim four,Neutral,8,q?\n',
    }
    for split, body in rows.items():
        (tmp_path / "data" / f"healthver_{split}.csv").write_text(header + body)
    return tmp_path


def test_scifact_examples(scifact_dir):
    corpus = scifact.load_corpus(scifact_dir)
    splits = scifact.load_examples(scifact_dir, corpus, dev_ratio=0.0)

    train = {ex.example_id: ex for ex in splits["train"]}
    assert set(train) == {"scifact-train-10-1", "scifact-train-10-3", "scifact-train-11-2"}

    sup = train["scifact-train-10-1"]
    assert sup.label == Label.SUPPORTS
    assert sup.rationale_ids == [0, 2]  # sorted, deduplicated
    assert sup.evidence == ["s0", "s1", "s2"]

    assert train["scifact-train-10-3"].label == Label.NEI
    assert train["scifact-train-10-3"].rationale_ids == []

    (test_ex,) = splits["test"]  # official dev becomes our test
    assert test_ex.label == Label.REFUTES
    assert test_ex.rationale_ids == [1]


def test_scifact_dev_split_is_by_claim_and_deterministic(scifact_dir):
    corpus = scifact.load_corpus(scifact_dir)
    a = scifact.load_examples(scifact_dir, corpus, dev_ratio=0.5, seed=1)
    b = scifact.load_examples(scifact_dir, corpus, dev_ratio=0.5, seed=1)
    assert [e.example_id for e in a["dev"]] == [e.example_id for e in b["dev"]]

    train_claims = {e.claim_id for e in a["train"]}
    dev_claims = {e.claim_id for e in a["dev"]}
    assert train_claims.isdisjoint(dev_claims)


def test_scifact_retrieval_queries_skip_nei_only_claims(scifact_dir):
    queries = scifact.load_retrieval_queries(scifact_dir, dev_ratio=0.0)
    assert [q.claim_id for q in queries["train"]] == ["10"]
    assert queries["train"][0].relevant_doc_ids == ["1"]


def test_healthver_examples(healthver_dir):
    splits = healthver.load_examples(healthver_dir)
    assert [len(splits[s]) for s in ("train", "dev", "test")] == [2, 1, 1]

    first = splits["train"][0]
    assert first.claim == "Claim one"  # stripped
    assert first.label == Label.SUPPORTS
    assert first.rationale_ids is None  # unknown, not empty
    assert first.topic_id == "5"
    assert splits["train"][1].label == Label.NEI
    assert splits["dev"][0].label == Label.REFUTES


def _example(**overrides):
    base = dict(
        example_id="x",
        source="scifact",
        split="train",
        claim_id="1",
        claim="c",
        evidence=["a", "b"],
        label=Label.SUPPORTS,
        rationale_ids=[0],
    )
    return VerificationExample(**(base | overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"rationale_ids": [5]},  # out of range
        {"label": Label.NEI, "rationale_ids": [0]},  # NEI with rationale
        {"rationale_ids": []},  # SUPPORTS without rationale
        {"evidence": []},  # empty evidence
    ],
)
def test_schema_rejects_invalid(overrides):
    with pytest.raises(ValidationError):
        _example(**overrides)


def test_schema_allows_unknown_rationales():
    assert _example(rationale_ids=None).rationale_ids is None


def test_scifact_beir_queries_include_cited_docs_and_nei_claims(scifact_dir):
    queries = scifact.load_retrieval_queries(scifact_dir, dev_ratio=0.0, relevance="beir")
    by_id = {q.claim_id: q.relevant_doc_ids for q in queries["train"]}
    assert by_id == {"10": ["1", "3"], "11": ["2"]}
