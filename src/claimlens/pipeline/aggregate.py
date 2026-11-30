"""Claim-level verdict from per-document verdicts.

A claim is checked against several documents. Each document gives SUPPORTS / REFUTES / NEI
with a confidence. The claim-level verdict adds CONFLICTING: confident evidence on both sides.

Rule (one parameter, tau): a document counts as evidence for its label only if the verifier's
probability for that label is at least tau. Then
  SUPPORTS and REFUTES evidence -> CONFLICTING
  only SUPPORTS                 -> SUPPORTS
  only REFUTES                  -> REFUTES
  none                          -> NEI
tau = 0 counts every non-NEI verdict ("any document decides").
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from claimlens.data.schema import Label


class ClaimLabel(StrEnum):
    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    CONFLICTING = "CONFLICTING"
    NEI = "NEI"


CLAIM_LABELS = list(ClaimLabel)


@dataclass(frozen=True)
class DocVerdict:
    doc_id: str
    label: Label
    confidence: float = 1.0  # probability of `label`; 1.0 when log-probs are unavailable


def combine(has_support: bool, has_refute: bool) -> ClaimLabel:
    if has_support and has_refute:
        return ClaimLabel.CONFLICTING
    if has_support:
        return ClaimLabel.SUPPORTS
    if has_refute:
        return ClaimLabel.REFUTES
    return ClaimLabel.NEI


def gold_claim_label(labels: Sequence[Label]) -> ClaimLabel:
    """Gold claim label from the gold labels of all its annotated evidence documents."""
    return combine(Label.SUPPORTS in labels, Label.REFUTES in labels)


def aggregate(verdicts: Sequence[DocVerdict], tau: float = 0.0) -> ClaimLabel:
    sup = any(v.label == Label.SUPPORTS and v.confidence >= tau for v in verdicts)
    ref = any(v.label == Label.REFUTES and v.confidence >= tau for v in verdicts)
    return combine(sup, ref)


def majority(verdicts: Sequence[DocVerdict]) -> ClaimLabel:
    """Baseline that cannot say CONFLICTING: most frequent non-NEI label (ties -> NEI)."""
    sup = sum(v.label == Label.SUPPORTS for v in verdicts)
    ref = sum(v.label == Label.REFUTES for v in verdicts)
    if sup == ref:
        return ClaimLabel.NEI
    return ClaimLabel.SUPPORTS if sup > ref else ClaimLabel.REFUTES


def per_class_f1(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> dict:
    out = {}
    for c in labels:
        tp = sum(g == c and p == c for g, p in zip(gold, pred, strict=True))
        fp = sum(g != c and p == c for g, p in zip(gold, pred, strict=True))
        fn = sum(g == c and p != c for g, p in zip(gold, pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {
            "precision": prec,
            "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "support": tp + fn,
        }
    return out


def macro_f1(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float:
    return sum(r["f1"] for r in per_class_f1(gold, pred, labels).values()) / len(labels)


def bootstrap_delta(
    gold: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    labels: Sequence[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Macro-F1(b) - macro-F1(a) with a 95% CI; one row per claim, so plain resampling."""
    rng = random.Random(seed)
    n = len(gold)
    deltas = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        g = [gold[i] for i in idx]
        deltas.append(
            macro_f1(g, [pred_b[i] for i in idx], labels)
            - macro_f1(g, [pred_a[i] for i in idx], labels)
        )
    deltas.sort()
    below = sum(d <= 0 for d in deltas) / n_boot
    above = sum(d >= 0 for d in deltas) / n_boot
    return {
        "delta": macro_f1(gold, pred_b, labels) - macro_f1(gold, pred_a, labels),
        "ci_low": deltas[int(0.025 * n_boot)],
        "ci_high": deltas[int(0.975 * n_boot) - 1],
        "p_value": min(1.0, 2 * min(below, above)),
    }
