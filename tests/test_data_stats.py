from claimlens.data.io import read_jsonl, write_jsonl
from claimlens.data.schema import Label, VerificationExample
from claimlens.data.stats import render_report, split_stats, topic_overlap


def _ex(i, label=Label.NEI, topic=None, split="train"):
    return VerificationExample(
        example_id=f"e{i}",
        source="healthver",
        split=split,
        claim_id=str(i),
        claim="a b c",
        evidence=["x y"],
        label=label,
        topic_id=topic,
    )


def test_jsonl_roundtrip(tmp_path):
    rows = [_ex(1, Label.SUPPORTS), _ex(2)]
    path = tmp_path / "out" / "x.jsonl"
    assert write_jsonl(path, rows) == 2
    assert read_jsonl(path, VerificationExample) == rows


def test_split_stats_counts_labels():
    s = split_stats([_ex(1, Label.SUPPORTS), _ex(2), _ex(3)])
    assert (s["examples"], s["SUPPORTS"], s["NEI"]) == (3, 1, 2)
    assert round(s["NEI_pct"]) == 67
    assert s["rationale_sents_mean"] is None  # HealthVer has no rationale annotation


def test_topic_overlap():
    train = [_ex(1, topic="a"), _ex(2, topic="b")]
    test = [_ex(3, topic="a", split="test"), _ex(4, topic="c", split="test")]
    o = topic_overlap(train, test)
    assert o == {"topics": 2, "topics_in_train": 1, "examples_pct": 50.0}


def test_render_report_has_sections():
    splits = {
        "train": [_ex(1, topic="a")],
        "dev": [_ex(2, topic="a", split="dev")],
        "test": [_ex(3, topic="b", split="test")],
    }
    report = render_report({"HealthVer": splits})
    assert "## HealthVer" in report
    assert "Topic overlap with train" in report
