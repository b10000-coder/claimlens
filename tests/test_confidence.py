import math

import pytest

from claimlens.verifier.confidence import (
    apply_temperature,
    ece,
    fit_temperature,
    label_distribution,
    risk_coverage,
)


def _lp(p):
    return math.log(p)


def test_label_distribution_reads_the_first_label_token():
    tokens = [
        ('{"', {}),
        ("rationale", {}),
        ('":', {}),
        (" [", {}),
        ("2", {}),
        ("],", {}),
        (' "', {}),
        ("label", {}),
        ('":', {}),
        (' "', {}),
        ("REF", {"REF": _lp(0.6), "SUP": _lp(0.3), "NE": _lp(0.05), "{": _lp(0.05)}),
        ("UTES", {}),
        ('"}', {}),
    ]
    d = label_distribution(tokens)
    assert d == pytest.approx({"REFUTES": 0.6 / 0.95, "SUPPORTS": 0.3 / 0.95, "NEI": 0.05 / 0.95})


def test_label_distribution_handles_quote_merged_into_label_token():
    tokens = [
        ('{"label":', {}),
        (' "NE', {' "NE': _lp(0.7), ' "SUP': _lp(0.2), ' "REF': _lp(0.1)}),
        ('I"}', {}),
    ]
    d = label_distribution(tokens)
    assert d["NEI"] == pytest.approx(0.7) and d["SUPPORTS"] == pytest.approx(0.2)


def test_label_distribution_none_without_label_key():
    assert label_distribution([("not json", {})]) is None


def test_temperature_scaling_and_fit():
    p = {"SUPPORTS": 0.9, "REFUTES": 0.05, "NEI": 0.05}
    assert apply_temperature(p, 1.0) == pytest.approx(p)
    assert apply_temperature(p, 2.0)["SUPPORTS"] < 0.9  # softer
    over = [{"SUPPORTS": 0.99, "REFUTES": 0.005, "NEI": 0.005}] * 10
    gold = ["SUPPORTS"] * 6 + ["REFUTES"] * 4  # 99% confident but only 60% right
    assert fit_temperature(over, gold) > 1.5


def test_ece_and_risk_coverage():
    conf = [0.95, 0.9, 0.6, 0.55]
    correct = [True, True, False, True]
    r = ece(conf, correct, n_bins=10)
    assert 0 <= r["ece"] <= 1 and sum(b["n"] for b in r["bins"]) == 4
    perfect = ece([1.0, 1.0], [True, True])
    assert perfect["ece"] == pytest.approx(0.0)
    rc = risk_coverage(conf, correct, [1.0, 0.5])
    assert rc[0]["accuracy"] == 0.75 and rc[1]["accuracy"] == 1.0 and rc[1]["kept"] == 2


def test_isotonic_is_monotone_and_fixes_underconfidence():
    from claimlens.verifier.confidence import fit_isotonic

    conf = [0.5] * 10 + [0.6] * 10 + [0.7] * 10
    correct = [True] * 8 + [False] * 2 + [True] * 9 + [False] + [True] * 10
    f = fit_isotonic(conf, correct)
    assert f(0.5) == pytest.approx(0.8) and f(0.6) == pytest.approx(0.9) and f(0.7) == 1.0
    assert f(0.55) <= f(0.65) <= f(0.99)


def test_auroc():
    from claimlens.verifier.confidence import auroc

    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
