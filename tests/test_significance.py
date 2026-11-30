from claimlens.data.schema import Label
from claimlens.verifier.significance import base_id, paired_bootstrap

S, R, N = Label.SUPPORTS, Label.REFUTES, Label.NEI


def test_base_id_strips_language_suffixes():
    assert base_id("healthver-dev-12-tr-tt") == base_id("healthver-dev-12-tr") == "healthver-dev-12"
    assert base_id("scifact-dev-3") == "scifact-dev-3"


def test_identical_systems_have_zero_delta_and_p_one():
    gold = [S, R, N] * 10
    clusters = [str(i // 3) for i in range(30)]
    r = paired_bootstrap(gold, gold, gold, clusters, n_boot=200)
    assert r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["p_value"] == 1.0
    assert r["n_clusters"] == 10


def test_clearly_better_system_is_significant():
    gold = [S, R, N] * 40
    clusters = [str(i // 3) for i in range(120)]
    bad = [N] * 120
    r = paired_bootstrap(gold, bad, gold, clusters, n_boot=500)
    assert r["delta"] > 0.5 and r["ci_low"] > 0 and r["p_value"] < 0.01
