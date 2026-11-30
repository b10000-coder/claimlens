import json

from claimlens.data.schema import Label, VerificationExample
from claimlens.training.dpo_data import assign_fold, build_pairs, split_folds, verdict_json
from claimlens.training.sft_data import target_json


def _ex(i, claim, label, rationale=None):
    return VerificationExample(
        example_id=f"scifact-train-{i}",
        source="scifact",
        split="train",
        claim_id=str(i),
        claim=claim,
        evidence=["s0", "s1", "s2"],
        rationale_ids=rationale,
        label=label,
    )


def test_folds_are_stable_claim_disjoint_and_balanced():
    examples = [_ex(i, f"claim {i // 3}", Label.NEI) for i in range(600)]
    f0, f1 = split_folds(examples)
    assert {e.claim for e in f0}.isdisjoint({e.claim for e in f1})
    assert 0.4 < len(f0) / 600 < 0.6
    assert assign_fold("claim 7") == assign_fold("claim 7")


def test_verdict_json_matches_sft_target_format():
    ex = _ex(0, "c", Label.SUPPORTS, [1, 2])
    assert verdict_json([1, 2], Label.SUPPORTS) == target_json(ex)


def test_build_pairs_keeps_only_clean_label_mistakes():
    nei = _ex(0, "a", Label.NEI, [])
    sup = _ex(1, "b", Label.SUPPORTS, [0])
    ref = _ex(2, "c", Label.REFUTES, [2])
    raw = {
        nei.example_id: json.dumps({"rationale": [1], "label": "SUPPORTS"}),  # mistake
        sup.example_id: json.dumps({"rationale": [0], "label": "SUPPORTS"}),  # correct
        ref.example_id: "not json at all",  # unparseable -> skipped
    }
    (pair,) = build_pairs([nei, sup, ref], raw)
    assert pair["error"] == "NEI->SUPPORTS"
    assert pair["chosen"] == target_json(nei)
    assert json.loads(pair["rejected"]) == {"rationale": [1], "label": "SUPPORTS"}


class _FakeTokenizer:
    """Character-level tokenizer with a minimal chat template."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        text = "".join(f"<{m['role']}>{m['content']}</s>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    eos_token = "</s>"


def test_tokenize_and_collate_pairs():
    import pytest

    torch = pytest.importorskip("torch")
    from claimlens.training.dpo_data import collate_pairs, tokenize_pair

    nei = _ex(0, "a", Label.NEI, [])
    pair = {
        "example": nei.model_dump(mode="json"),
        "chosen": target_json(nei),
        "rejected": verdict_json([0, 1], Label.SUPPORTS),
        "error": "NEI->SUPPORTS",
    }
    row = tokenize_pair(_FakeTokenizer(), pair, {}, max_length=4096)
    chosen_answer = "".join(chr(t) for t in row["chosen_labels"] if t != -100)
    rejected_answer = "".join(chr(t) for t in row["rejected_labels"] if t != -100)
    assert chosen_answer.startswith(pair["chosen"]) and rejected_answer.startswith(pair["rejected"])
    n_prompt = sum(t == -100 for t in row["chosen_labels"])
    assert n_prompt == sum(t == -100 for t in row["rejected_labels"])  # same prompt
    assert tokenize_pair(_FakeTokenizer(), pair, {}, max_length=10) is None

    batch = collate_pairs([row | {"ref_chosen": -1.0, "ref_rejected": -2.0}], pad_id=0)
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"].sum(1).tolist() == [
        len(row["chosen_input_ids"]),
        len(row["rejected_input_ids"]),
    ]
    assert torch.equal(batch["ref_rejected"], torch.tensor([-2.0]))
