from claimlens.data.schema import Label, VerificationExample
from claimlens.data.translate import consistency_flags
from claimlens.data.translations import TranslationCache, claims_to_translate, to_turkish


def _ex(claim, split="dev", i=0):
    return VerificationExample(
        example_id=f"healthver-{split}-{i}",
        source="healthver",
        split=split,
        claim_id=str(i),
        claim=claim,
        evidence=["evidence"],
        label=Label.NEI,
    )


def test_consistency_flags_catch_the_known_errors():
    # 12B weakened a negation into a hedge
    assert "hedge_mismatch" in consistency_flags(
        "social distancing can not help you", "Sosyal mesafe yeterli olmayabilir."
    )
    # 12B added a hedge (uppercase Turkish İ must be handled)
    assert "hedge_mismatch" in consistency_flags(
        "VITAMIN D LEVELS increase COVID-19 MORTALITY RATES",
        "D VİTAMİNİ SEVİYELERİ COVID-19 ÖLÜM ORANLARINI ARTIRABİLİR.",
    )
    # 4B dropped a hedge
    assert "hedge_mismatch" in consistency_flags(
        "The brain may be affected by the virus.", "Beyin virüsten etkilenen bir organdır."
    )
    # faithful translations pass
    assert (
        consistency_flags(
            "The new coronavirus may cause migraine attacks.",
            "Yeni koronavirüs migren ataklarına neden olabilir.",
        )
        == []
    )
    assert (
        consistency_flags(
            "VITAMIN D LEVELS increase COVID-19 MORTALITY RATES",
            "D VİTAMİNİ SEVİYELERİ COVID-19 ÖLÜM ORANLARINI ARTIRIR",
        )
        == []
    )


def test_consistency_flags_numbers_length_empty():
    assert "number_mismatch" in consistency_flags("Cuts risk by 20%.", "Riski %25 azaltır.")
    assert consistency_flags("Cuts risk by 2.5%.", "Riski %2,5 azaltır.") == []
    assert "too_short" in consistency_flags("A long claim about many things here.", "Kısa.")
    assert consistency_flags("Anything.", "  ") == ["empty"]


def test_claims_to_translate_orders_eval_first_and_samples_train_by_claim():
    eval_ex = [_ex("b eval"), _ex("a eval")]
    train_ex = [_ex(f"t{i}", "train", i) for i in range(8)] + [_ex("t0", "train", 99)]
    ordered, selected = claims_to_translate(eval_ex, train_ex, train_fraction=0.25, seed=1)
    assert ordered[:2] == ["a eval", "b eval"]
    assert len(selected) == 2  # 25% of 8 unique train claims
    assert set(ordered[2:]) == selected
    again, _ = claims_to_translate(eval_ex, train_ex, train_fraction=0.25, seed=1)
    assert again == ordered


def test_translation_cache_resumes(tmp_path):
    path = tmp_path / "c.jsonl"
    TranslationCache(path).add("Claim.", "İddia.", "m", "raw")
    cache = TranslationCache(path)
    assert cache.get("Claim.") == "İddia."
    assert cache.get("Other.") is None


def test_to_turkish_keeps_evidence_and_marks_language():
    (tr,) = to_turkish([_ex("Claim."), _ex("Missing.")], {"Claim.": "İddia."})
    assert (tr.claim, tr.lang, tr.evidence) == ("İddia.", "tr", ["evidence"])
    assert tr.example_id.endswith("-tr")


def test_consistency_flags_can_and_related_are_not_false_alarms():
    assert (
        consistency_flags(
            "Anthrax spores can be disposed of easily.",
            "Antraks sporları kolayca bertaraf edilebilir.",
        )
        == []
    )
    assert (
        consistency_flags(
            "AMPK activation increases inflammation-related fibrosis.",
            "AMPK aktivasyonu iltihapla ilişkili fibrozisi artırır.",
        )
        == []
    )
    assert consistency_flags("Masks can not help you.", "Maskeler yardımcı olamaz.") == []
    assert "hedge_mismatch" in consistency_flags(
        "5G networks facilitate the spread of the coronavirus.",
        "5G ağları koronavirüsün yayılmasına katkıda bulunabilir.",
    )


def test_modality_instruction_goes_before_the_text():
    from claimlens.data.translate import translation_messages

    plain = translation_messages("Claim.")[0]["content"]
    strict = translation_messages("Claim.", keep_modality=True)[0]["content"]
    assert plain.endswith("\n\n\nClaim.") and strict.endswith("\n\n\nClaim.")
    assert "degree of certainty" in strict and "degree of certainty" not in plain


def test_stabil_and_availability_are_not_hedges():
    assert (
        consistency_flags("The virus is stable on surfaces.", "Virüs yüzeylerde stabil kalır.")
        == []
    )
    assert (
        consistency_flags(
            "Availability of safe places is effective.",
            "Güvenli yerlerin bulunabilirliği etkilidir.",
        )
        == []
    )
    assert "hedge_mismatch" in consistency_flags(
        "The virus is stable on surfaces.", "Virüs yüzeylerde stabil kalabilir."
    )


def test_apply_review_writes_corrections_and_rejects_bad_rows(tmp_path):
    import pytest

    from claimlens.data.translations import apply_review

    cache = TranslationCache(tmp_path / "c.jsonl")
    cache.add("A.", "A-eski.", "m", "raw")
    cache.add("B.", "B-tr.", "m", "raw")
    rows = [
        {"en": "A.", "ok": "n", "corrected_tr": "A-yeni.", "prefilled_by": "llm"},
        {"en": "B.", "ok": "Y", "corrected_tr": ""},
        {"en": "B.", "ok": "", "corrected_tr": ""},
    ]
    stats = apply_review(cache, rows)
    assert stats == {"reviewed": 2, "ok": 1, "corrected": 1, "unreviewed": 1}
    cache.compact()
    reloaded = TranslationCache(tmp_path / "c.jsonl")
    assert reloaded.get("A.") == "A-yeni."
    assert reloaded.rows["A."]["model"] == "review:llm"
    assert len((tmp_path / "c.jsonl").read_text().splitlines()) == 2
    with pytest.raises(ValueError, match="corrected_tr is empty"):
        apply_review(cache, [{"en": "A.", "ok": "n", "corrected_tr": ""}])
    with pytest.raises(ValueError, match="not in translation cache"):
        apply_review(cache, [{"en": "Z.", "ok": "y"}])


def test_back_translation_prompt_and_translate_test_examples():
    from claimlens.data.translate import back_translation_messages
    from claimlens.data.translations import to_translate_test

    prompt = back_translation_messages("İddia.")[0]["content"]
    assert "Turkish (tr) to English (en)" in prompt and prompt.endswith("\n\n\nİddia.")
    tr = _ex("İddia.").model_copy(update={"lang": "tr", "example_id": "x-tr"})
    (tt,) = to_translate_test([tr, _ex("Eksik.")], {"İddia.": "Claim."})
    assert (tt.claim, tt.lang, tt.example_id) == ("Claim.", "en", "x-tr-tt")
