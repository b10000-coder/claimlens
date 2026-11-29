import json

from claimlens.data.schema import Label, VerificationExample
from claimlens.training.sft_data import (
    mix_examples,
    prompt_and_completion,
    target_json,
    tokenize_example,
)
from claimlens.verifier.parse import parse_verdict


def _ex(label, rationale=None, evidence=("s0", "s1"), source="scifact", i=0):
    return VerificationExample(
        example_id=f"{source}-{i}",
        source=source,
        split="train",
        claim_id=str(i),
        claim="claim text",
        evidence=list(evidence),
        rationale_ids=rationale,
        label=label,
    )


class FakeTokenizer:
    """Minimal chat-template tokenizer: one token per character."""

    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        think = "" if kwargs.get("enable_thinking", True) else "<nothink>"
        text = "".join(f"<{m['role']}>{m['content']}<end>" for m in messages)
        if add_generation_prompt:
            text += f"<assistant>{think}"
        elif messages[-1]["role"] == "assistant":
            # history rendering puts the think marker inside the assistant turn
            last = messages[-1]
            head = "".join(f"<{m['role']}>{m['content']}<end>" for m in messages[:-1])
            text = f"{head}<assistant>{think}{last['content']}<end>"
        return text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_target_json_key_order_and_roundtrip():
    out = target_json(_ex(Label.SUPPORTS, rationale=[1]))
    assert list(json.loads(out)) == ["rationale", "explanation", "label"]
    v = parse_verdict(out, n_sentences=2)
    assert (v.label, v.rationale_ids, v.status) == (Label.SUPPORTS, [1], "ok")


def test_target_rationale_rules():
    assert json.loads(target_json(_ex(Label.NEI, rationale=[])))["rationale"] == []
    hv = _ex(Label.REFUTES, rationale=None, evidence=("passage",), source="healthver")
    assert json.loads(target_json(hv))["rationale"] == [0]


def test_prompt_and_completion_matches_inference_prompt():
    tok = FakeTokenizer()
    ex = _ex(Label.SUPPORTS, rationale=[0])
    prompt, completion = prompt_and_completion(tok, ex, {"enable_thinking": False})
    assert prompt.endswith("<assistant><nothink>")  # same as generation prompt
    assert completion == target_json(ex) + "<end>"  # template's own end-of-turn


def test_tokenize_masks_prompt_and_skips_too_long():
    tok = FakeTokenizer()
    ex = _ex(Label.NEI, rationale=[])
    row = tokenize_example(tok, ex, {"enable_thinking": False}, max_length=10_000)
    n_prompt = sum(1 for x in row["labels"] if x == -100)
    prompt, completion = prompt_and_completion(tok, ex, {"enable_thinking": False})
    assert n_prompt == len(prompt)
    assert row["labels"][n_prompt:] == row["input_ids"][n_prompt:]
    assert len(row["input_ids"]) == len(row["attention_mask"])
    assert tokenize_example(tok, ex, {"enable_thinking": False}, max_length=10) is None


def test_mix_examples_is_deterministic_and_capped():
    a = [_ex(Label.NEI, [], i=i) for i in range(5)]
    b = [_ex(Label.NEI, [], source="healthver", i=i) for i in range(5)]
    m1 = mix_examples([a, b], max_samples=4, seed=1)
    m2 = mix_examples([a, b], max_samples=4, seed=1)
    assert [e.example_id for e in m1] == [e.example_id for e in m2]
    assert len(m1) == 4
