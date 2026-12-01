import json

from claimlens.data.schema import Document, Label
from claimlens.pipeline.aggregate import ClaimLabel
from claimlens.pipeline.decompose import parse_claims
from claimlens.pipeline.graph import Pipeline, PipelineConfig
from claimlens.pipeline.review_queue import ReviewQueue
from claimlens.pipeline.verify import PairResult

CORPUS = {
    f"d{i}": Document(
        doc_id=f"d{i}", title=f"T{i}", sentences=[f"s{i}a", f"s{i}b"], source="scifact"
    )
    for i in range(4)
}


class FakeRetriever:
    name = "fake"

    def index(self, docs):
        pass

    def search(self, queries, k):
        return [[(f"d{j}", 1.0) for j in range(k)] for _ in queries]


def fake_verifier(script):
    """script[(claim, doc_id)] -> (label, confidence)."""

    def verify(pairs):
        out = []
        for claim, doc in pairs:
            label, conf = script.get((claim, doc.doc_id), (Label.NEI, 0.9))
            out.append(PairResult(label, conf, [1] if label != Label.NEI else []))
        return out

    return verify


def make(script, **cfg):
    return Pipeline(
        retriever=FakeRetriever(),
        corpus=CORPUS,
        verifier=fake_verifier(script),
        decomposer=lambda text: [s.strip() for s in text.split(".") if s.strip()],
        queue=ReviewQueue(":memory:"),
        config=PipelineConfig(top_k=3, **cfg),
    )


def test_single_claim_supported_with_rationale_text():
    p = make({("c", "d1"): (Label.SUPPORTS, 0.97)})
    r = p.run("c")
    (c,) = r.claims
    assert c.label == ClaimLabel.SUPPORTS and c.confidence == 0.97 and c.route == "auto"
    assert c.documents[1].rationale == ["s1b"]
    assert set(r.timings_s) == {"decompose", "retrieve", "verify", "aggregate", "route"}


def test_conflicting_goes_to_review_queue():
    p = make({("c", "d0"): (Label.SUPPORTS, 0.9), ("c", "d2"): (Label.REFUTES, 0.8)})
    (c,) = p.run("c").claims
    assert c.label == ClaimLabel.CONFLICTING and c.confidence == 0.8
    assert c.route == "human_review"
    assert [x["claim"] for x in p.queue.pending()] == ["c"]


def test_low_confidence_routed_and_decomposition():
    p = make(
        {("a", "d0"): (Label.SUPPORTS, 0.99), ("b", "d0"): (Label.REFUTES, 0.55)},
        review_threshold=0.7,
    )
    r = p.run("a. b.", decompose=True)
    assert [c.claim for c in r.claims] == ["a", "b"]
    assert [c.route for c in r.claims] == ["auto", "human_review"]


def test_empty_decomposition_falls_back_to_sentences():
    p = make({("B is not C.", "d0"): (Label.REFUTES, 0.9)})
    p.decomposer = lambda text: []
    r = p.run("A causes B. B is not C.", decompose=True)
    assert r.decomposition == "fallback"
    assert [c.claim for c in r.claims] == ["A causes B.", "B is not C."]
    assert r.claims[1].label == ClaimLabel.REFUTES


def test_empty_input_skips_verification():
    r = make({}).run("   ")
    assert r.claims == [] and "verify" not in r.timings_s


def test_split_sentences():
    from claimlens.pipeline.decompose import split_sentences

    assert split_sentences("A is B. 50% of C are D! (E) is F") == [
        "A is B.",
        "50% of C are D!",
        "(E) is F",
    ]
    assert split_sentences("e.g. vitamin D") == ["e.g. vitamin D"]


def test_parse_claims():
    raw = 'Sure: {"claims": ["A causes B.", " a causes b. ", "", 3]}'
    assert parse_claims(raw) == ["A causes B."]
    assert parse_claims("no json") == []
    assert parse_claims(json.dumps({"claims": []})) == []


def test_review_queue_resolve():
    q = ReviewQueue(":memory:")
    p = make({("c", "d0"): (Label.SUPPORTS, 0.9), ("c", "d1"): (Label.REFUTES, 0.9)})
    p.queue = q
    p.run("c")
    (item,) = q.pending()
    q.resolve(item["id"], "SUPPORTS")
    assert q.pending() == []


def test_document_verifier_applies_temperature_and_parses():
    import math

    from claimlens.pipeline.verify import DocumentVerifier
    from claimlens.verifier.client import LLMClient

    class FakeClient(LLMClient):
        async def complete_many(self, batch, on_result, on_logprobs=None):
            for i, _ in enumerate(batch):
                tokens = [
                    ('{"rationale": [1], "label": "', {}),
                    ("SUP", {"SUP": math.log(0.8), "REF": math.log(0.2)}),
                    ('PORTS"}', {}),
                ]
                on_logprobs(i, tokens)
                on_result(i, '{"rationale": [1], "label": "SUPPORTS"}', 0.1)

    client = FakeClient("http://x", "m", prompt_variant="sft", top_logprobs=20)
    doc = CORPUS["d0"]
    (raw,) = DocumentVerifier(client, temperature=1.0)([("c", doc)])
    (soft,) = DocumentVerifier(client, temperature=2.0)([("c", doc)])
    assert raw.label == Label.SUPPORTS and raw.rationale_ids == [1]
    assert abs(raw.confidence - 0.8) < 1e-6
    assert 0.5 < soft.confidence < raw.confidence


def test_match_claims_one_to_one():
    from claimlens.pipeline.decompose import match_claims, token_f1

    assert token_f1("A causes B", "a causes b") == 1.0
    gold = ["Aspirin reduces fever.", "Vitamin D prevents fractures."]
    pred = ["Vitamin D may prevent fractures.", "Aspirin reduces fever.", "Unrelated text here."]
    assert match_claims(gold, pred) == [(0, 1), (1, 0)]
