import json

from fastapi.testclient import TestClient

from claimlens.api.app import create_app
from claimlens.api.build import load_calibration
from claimlens.data.schema import Document, Label
from claimlens.pipeline.graph import Pipeline, PipelineConfig
from claimlens.pipeline.review_queue import ReviewQueue
from claimlens.pipeline.verify import PairResult

CORPUS = {
    f"d{i}": Document(doc_id=f"d{i}", title=f"T{i}", sentences=[f"s{i}"], source="scifact")
    for i in range(3)
}


class FakeRetriever:
    name = "fake"

    def index(self, docs):
        pass

    def search(self, queries, k):
        return [[(f"d{j}", 1.0) for j in range(k)] for _ in queries]


def make_client(script, decomposer=None):
    def verify(pairs):
        return [
            PairResult(*script.get((c, d.doc_id), (Label.NEI, 0.9)), rationale_ids=[0])
            for c, d in pairs
        ]

    pipe = Pipeline(
        retriever=FakeRetriever(),
        corpus=CORPUS,
        verifier=verify,
        decomposer=decomposer,
        queue=ReviewQueue(":memory:"),
        config=PipelineConfig(top_k=2, review_threshold=0.7),
    )
    return TestClient(create_app(pipe, {"verifier": "fake"}))


def test_verify_claim_and_route():
    client = make_client(
        {("c", "d0"): (Label.SUPPORTS, 0.95), ("weak", "d0"): (Label.SUPPORTS, 0.6)}
    )
    r = client.post("/verify", json={"text": "c"}).json()
    assert r["claims"][0]["label"] == "SUPPORTS" and r["claims"][0]["route"] == "auto"
    assert r["decomposition"] == "off" and "verify" in r["timings_s"]
    weak = client.post("/verify", json={"text": "weak"}).json()["claims"][0]
    assert weak["route"] == "human_review"


def test_review_flow():
    client = make_client({("c", "d0"): (Label.SUPPORTS, 0.9), ("c", "d1"): (Label.REFUTES, 0.9)})
    assert client.post("/verify", json={"text": "c"}).json()["claims"][0]["label"] == "CONFLICTING"
    (item,) = client.get("/reviews").json()
    assert client.post(f"/reviews/{item['id']}", json={"label": "SUPPORTS"}).status_code == 200
    assert client.get("/reviews").json() == []
    assert client.post(f"/reviews/{item['id']}", json={"label": "SUPPORTS"}).status_code == 404


def test_input_validation():
    client = make_client({})
    assert client.post("/verify", json={"text": ""}).status_code == 422
    assert client.post("/verify", json={"text": "x" * 4001}).status_code == 422
    assert client.post("/verify", json={"text": "a. b.", "mode": "answer"}).status_code == 400
    assert client.get("/health").json()["status"] == "ok"


def test_answer_mode_decomposes():
    client = make_client({}, decomposer=lambda t: ["a", "b"])
    r = client.post("/verify", json={"text": "a and b", "mode": "answer"}).json()
    assert [c["claim"] for c in r["claims"]] == ["a", "b"] and r["decomposition"] == "model"


def test_load_calibration(tmp_path):
    p = tmp_path / "cal.json"
    p.write_text(
        json.dumps(
            {
                "temperature": 4.5,
                "default_coverage": 0.8,
                "thresholds": {"0.80": 0.64, "0.90": 0.59},
            }
        )
    )
    assert load_calibration(p) == (4.5, 0.64, 0.8)
    assert load_calibration(p, 0.9) == (4.5, 0.59, 0.9)
