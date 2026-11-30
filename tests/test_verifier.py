import pytest

from claimlens.data.schema import Label, VerificationExample
from claimlens.verifier.evaluate import RawStore, generate, load_examples, score
from claimlens.verifier.metrics import classification_metrics
from claimlens.verifier.parse import normalize_label, parse_verdict
from claimlens.verifier.prompt import build_messages, format_evidence, verdict_schema


# -- prompt ------------------------------------------------------------------
def test_prompt_numbers_sentences():
    assert format_evidence(["a", "b"]) == "[0] a\n[1] b"
    msgs = build_messages("claim x", ["s0"])
    assert msgs[0]["role"] == "system"
    assert "Claim: claim x" in msgs[1]["content"]
    assert "[0] s0" in msgs[1]["content"]


def test_prompt_variants_and_schemas():
    zs = build_messages("c", ["s"], "zeroshot")[1]["content"]
    sft = build_messages("c", ["s"], "sft")[1]["content"]
    assert '"explanation"' in zs
    assert '"explanation"' not in sft
    assert list(verdict_schema("zeroshot")["properties"]) == ["rationale", "explanation", "label"]
    assert list(verdict_schema("sft")["properties"]) == ["rationale", "label"]
    assert verdict_schema("sft")["required"] == ["rationale", "label"]
    with pytest.raises(ValueError):
        build_messages("c", ["s"], "nope")


def test_parse_sft_output_without_explanation():
    v = parse_verdict('{"rationale": [1], "label": "REFUTES"}', 2)
    assert (v.label, v.rationale_ids, v.status, v.explanation) == (Label.REFUTES, [1], "ok", "")


# -- parser ------------------------------------------------------------------
def test_parse_clean_json():
    v = parse_verdict('{"rationale": [2, 0, 9], "explanation": "e", "label": "SUPPORTS"}', 3)
    assert (v.label, v.rationale_ids, v.status) == (Label.SUPPORTS, [0, 2], "ok")


def test_parse_strips_think_and_fences():
    raw = '<think>hmm REFUTES?</think>\n```json\n{"rationale": [1], "label": "refuted"}\n```'
    v = parse_verdict(raw, 2)
    assert (v.label, v.rationale_ids, v.status) == (Label.REFUTES, [1], "ok")


def test_parse_nei_drops_rationale():
    v = parse_verdict('{"rationale": [0], "label": "NOT ENOUGH INFO"}', 2)
    assert (v.label, v.rationale_ids) == (Label.NEI, [])


def test_parse_recovers_label_from_broken_json():
    v = parse_verdict('{"rationale": [0, "explanation": "x", "label": "SUPPORTS"', 2)
    assert (v.label, v.status) == (Label.SUPPORTS, "recovered")


def test_parse_failed_and_ambiguous():
    assert parse_verdict("I cannot decide.", 2).status == "failed"
    assert parse_verdict("SUPPORTS or REFUTES, unclear", 2).status == "failed"
    assert parse_verdict("", 2).status == "failed"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("support", Label.SUPPORTS), ("Contradicts", Label.REFUTES), ("neutral", Label.NEI)],
)
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


# -- metrics -----------------------------------------------------------------
def test_classification_metrics():
    S, R, N = Label.SUPPORTS, Label.REFUTES, Label.NEI
    m = classification_metrics([S, S, R, N], [S, N, R, N])
    assert m["accuracy"] == 0.75
    assert m["SUPPORTS_recall"] == 0.5
    assert m["NEI_precision"] == 0.5
    assert m["confusion"]["SUPPORTS"]["NEI"] == 1
    assert m["macro_f1"] == pytest.approx((2 / 3 + 1.0 + 2 / 3) / 3)


# -- evaluate ----------------------------------------------------------------
def _ex(i, label, rationale=None, n_sent=2):
    return VerificationExample(
        example_id=f"e{i}",
        source="scifact",
        split="test",
        claim_id=str(i),
        claim=f"claim {i}",
        evidence=[f"s{j}" for j in range(n_sent)],
        rationale_ids=rationale,
        label=label,
    )


class FakeClient:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = 0

    async def complete_many(self, batch, on_result):
        for i, _ in enumerate(batch):
            self.calls += 1
            on_result(i, self.outputs[i], 0.1 * (i + 1))


def test_generate_is_resumable_and_score(tmp_path):
    examples = [_ex(0, Label.SUPPORTS, [1]), _ex(1, Label.NEI, [])]
    store = RawStore(tmp_path / "raw.jsonl")
    client = FakeClient(['{"rationale": [1], "label": "SUPPORTS"}', "garbage"])
    assert generate(client, examples, store) == 2

    # reload from disk: nothing left to generate
    store2 = RawStore(tmp_path / "raw.jsonl")
    assert generate(FakeClient([]), examples, store2) == 0

    m = score(examples, store2)
    assert m["accuracy"] == 1.0  # failed parse counted as NEI, gold is NEI
    assert m["status_failed"] == 0.5
    assert m["rationale"]["f1"] == 1.0  # only the SUPPORTS example has gold rationale
    assert m["latency_p95_s"] == pytest.approx(0.2)


def test_load_examples_limit_is_deterministic(tmp_path):
    (tmp_path / "scifact").mkdir()
    rows = [_ex(i, Label.NEI, []).model_dump_json() for i in range(10)]
    (tmp_path / "scifact" / "test.jsonl").write_text("\n".join(rows))
    a = load_examples(tmp_path, "scifact", "test", limit=3, seed=1)
    b = load_examples(tmp_path, "scifact", "test", limit=3, seed=1)
    assert [e.example_id for e in a] == [e.example_id for e in b]
    assert len(a) == 3


def test_llm_client_survives_multiple_event_loops():
    """Regression: reusing one client across asyncio.run() calls broke keep-alive pools."""
    import asyncio
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    pytest.importorskip("openai")
    from claimlens.verifier.client import LLMClient

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive, like Ollama / vLLM

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            message = {"role": "assistant", "content": '{"rationale": [], "label": "NEI"}'}
            body = {
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            }
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = LLMClient(base_url=f"http://127.0.0.1:{server.server_port}/v1", model="m")
        results = []
        for _ in range(2):
            batch = [[{"role": "user", "content": "x"}]] * 2
            asyncio.run(client.complete_many(batch, lambda i, t, lat: results.append(t)))
        assert len(results) == 4
    finally:
        server.shutdown()


def test_generate_stores_label_probs_when_logprobs_requested(tmp_path):
    from claimlens.data.schema import Label, VerificationExample
    from claimlens.verifier.evaluate import RawStore, generate

    class FakeLogprobClient:
        prompt_variant = "sft"
        top_logprobs = 5

        async def complete_many(self, batch, on_result, on_logprobs=None):
            tokens = [('{"label": "', {}), ("SUP", {"SUP": -0.1, "NE": -2.5}), ('PORTS"}', {})]
            for i in range(len(batch)):
                on_logprobs(i, tokens)
                on_result(i, '{"label": "SUPPORTS"}', 0.1)

    ex = VerificationExample(
        example_id="e1",
        source="scifact",
        split="dev",
        claim_id="1",
        claim="c",
        evidence=["s"],
        label=Label.SUPPORTS,
    )
    store = RawStore(tmp_path / "p.jsonl")
    generate(FakeLogprobClient(), [ex], store)
    probs = RawStore(tmp_path / "p.jsonl").rows["e1"]["label_probs"]
    assert probs["SUPPORTS"] > 0.9 and probs["REFUTES"] == 0.0
