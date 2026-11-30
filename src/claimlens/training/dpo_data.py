"""Preference pairs for DPO from the model's own held-out mistakes (cross-fitting).

Train claims are split into two folds by a hash of the claim text. A model trained on one
fold labels the other, so its mistakes are genuine (the full SFT model has memorised the
train set and makes almost none there). Each mistake becomes a pair:
chosen = gold answer, rejected = the model's wrong answer, in the same JSON format.
"""

import hashlib
import json
from collections.abc import Iterable, Sequence

from claimlens.data.schema import Label, VerificationExample
from claimlens.training.sft_data import target_json
from claimlens.verifier.parse import parse_verdict


def assign_fold(claim: str, k: int = 2) -> int:
    """Stable fold id from the claim text (all evidence pairs of a claim share a fold)."""
    return int(hashlib.md5(claim.encode("utf-8")).hexdigest(), 16) % k


def split_folds(examples: Iterable[VerificationExample], k: int = 2) -> list[list]:
    folds: list[list[VerificationExample]] = [[] for _ in range(k)]
    for ex in examples:
        folds[assign_fold(ex.claim, k)].append(ex)
    return folds


def verdict_json(rationale_ids: Sequence[int], label: Label) -> str:
    """Same text format as the SFT target (key order and spacing)."""
    return json.dumps({"rationale": list(rationale_ids), "label": label.value})


def build_pairs(examples: Iterable[VerificationExample], raw_by_id: dict[str, str]) -> list[dict]:
    """One pair per label mistake; unparseable outputs are skipped (not a clean answer)."""
    pairs = []
    for ex in examples:
        raw = raw_by_id.get(ex.example_id)
        if raw is None:
            continue
        v = parse_verdict(raw, len(ex.evidence))
        if v.status == "failed" or v.label is None or v.label == ex.label:
            continue
        pairs.append(
            {
                "example": ex.model_dump(mode="json"),
                "chosen": target_json(ex),
                "rejected": verdict_json(v.rationale_ids, v.label),
                "error": f"{ex.label.value}->{v.label.value}",
            }
        )
    return pairs
