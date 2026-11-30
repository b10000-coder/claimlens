from claimlens.data.schema import Label
from claimlens.pipeline.aggregate import (
    ClaimLabel,
    DocVerdict,
    aggregate,
    bootstrap_delta,
    gold_claim_label,
    macro_f1,
    majority,
)

S, R, N = Label.SUPPORTS, Label.REFUTES, Label.NEI


def v(label, conf=1.0):
    return DocVerdict("d", label, conf)


def test_gold_claim_label():
    assert gold_claim_label([S, N, R]) == ClaimLabel.CONFLICTING
    assert gold_claim_label([S, N]) == ClaimLabel.SUPPORTS
    assert gold_claim_label([R]) == ClaimLabel.REFUTES
    assert gold_claim_label([N, N]) == ClaimLabel.NEI


def test_aggregate_threshold_drops_weak_evidence():
    verdicts = [v(S, 0.95), v(R, 0.6), v(N, 0.99)]
    assert aggregate(verdicts, 0.0) == ClaimLabel.CONFLICTING
    assert aggregate(verdicts, 0.7) == ClaimLabel.SUPPORTS
    assert aggregate(verdicts, 0.99) == ClaimLabel.NEI


def test_majority_never_conflicting():
    assert majority([v(S), v(S), v(R)]) == ClaimLabel.SUPPORTS
    assert majority([v(S), v(R)]) == ClaimLabel.NEI
    assert majority([v(N)]) == ClaimLabel.NEI


def test_macro_f1_and_bootstrap():
    labels = ["A", "B"]
    gold = ["A", "B", "A", "B"]
    assert macro_f1(gold, gold, labels) == 1.0
    d = bootstrap_delta(gold, ["A"] * 4, gold, labels, n_boot=200)
    assert d["delta"] > 0 and d["ci_low"] <= d["delta"] <= d["ci_high"]
