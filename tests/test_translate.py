import pytest

from claimlens.data.translate import clean_translation, risk_flags, translation_messages


def test_translation_messages_contains_text():
    (msg,) = translation_messages("Aspirin may reduce risk.")
    assert msg["role"] == "user"
    assert msg["content"].endswith("Aspirin may reduce risk.")
    assert "Turkish (tr)" in msg["content"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"Aspirin riski azaltabilir."', "Aspirin riski azaltabilir."),
        ("Translation: Aspirin riski azaltabilir.", "Aspirin riski azaltabilir."),
        ("Türkçe: Aspirin riski azaltabilir.", "Aspirin riski azaltabilir."),
        ("```\nAspirin riski azaltabilir.\n```", "Aspirin riski azaltabilir."),
        ("  Aspirin riski azaltabilir.  ", "Aspirin riski azaltabilir."),
    ],
)
def test_clean_translation(raw, expected):
    assert clean_translation(raw) == expected


def test_risk_flags():
    assert risk_flags("Vitamin D may not reduce infections by 20%.") == [
        "hedge",
        "negation",
        "number",
    ]
    assert risk_flags("Aspirin reduces heart attacks.") == []
    assert risk_flags("Masks don't work") == ["negation"]
