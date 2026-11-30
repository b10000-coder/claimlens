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
        nei.example_id: json.dumps({"rationale": [1], "label": "SUPPORTS"}),
        sup.example_id: json.dumps({"rationale": [0], "label": "SUPPORTS"}),
        ref.example_id: "not json at all",
    }
    (pair,) = build_pairs([nei, sup, ref], raw)
    assert pair["error"] == "NEI->SUPPORTS"
    assert pair["chosen"] == target_json(nei)
    assert json.loads(pair["rejected"]) == {"rationale": [1], "label": "SUPPORTS"}
