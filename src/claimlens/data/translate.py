"""Claim translation (EN -> TR) with an LLM served over an OpenAI-compatible API.

Only claims are translated; evidence stays in English (TR claim -> EN evidence).
"""

import re

# Same wording as TranslateGemma's chat template, used for every translator so that
# model comparisons are fair.
TRANSLATION_PROMPT = (
    "You are a professional English (en) to Turkish (tr) translator. Your goal is to "
    "accurately convey the meaning and nuances of the original English text while adhering "
    "to Turkish grammar, vocabulary, and cultural sensitivities. Produce only the Turkish "
    "translation, without any additional explanations or commentary. Please translate the "
    "following English text into Turkish:\n\n\n{text}"
)

# Signals whose meaning a translation must keep; a lost hedge or negation can flip the
# gold label (e.g. "may reduce" -> "reduces" turns NEI-ish evidence into SUPPORTS).
_HEDGE = re.compile(
    r"\b(may|might|could|can|suggests?|associated|likely|possibly|potential(ly)?)\b", re.I
)
_NEGATION = re.compile(r"\b(not|no|never|without|none|neither|nor|cannot)\b|n't\b", re.I)
_NUMBER = re.compile(r"\d")


# TR -> EN for the translate-test baseline (same TranslateGemma wording, languages swapped).
BACK_TRANSLATION_PROMPT = (
    "You are a professional Turkish (tr) to English (en) translator. Your goal is to "
    "accurately convey the meaning and nuances of the original Turkish text while adhering "
    "to English grammar, vocabulary, and cultural sensitivities. Produce only the English "
    "translation, without any additional explanations or commentary. Please translate the "
    "following Turkish text into English:\n\n\n{text}"
)


def back_translation_messages(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": BACK_TRANSLATION_PROMPT.format(text=text)}]


# Appended for a second pass on claims whose certainty changed in translation.
MODALITY_INSTRUCTION = (
    "Keep exactly the same degree of certainty as the English. If the English states "
    "something as a fact, the Turkish must also be a definite statement (for example "
    "'increases' -> 'artırır', never 'artırabilir'). Use '-abilir' or 'olabilir' only where "
    "the English has may, might, could or can. Do not soften or strengthen verbs (for "
    "example 'prevents' -> 'önler', not 'riskini azaltabilir')."
)


def translation_messages(text: str, keep_modality: bool = False) -> list[dict[str, str]]:
    prompt = TRANSLATION_PROMPT.format(text=text)
    if keep_modality:
        prompt = prompt.replace("Please translate", f"{MODALITY_INSTRUCTION} Please translate")
    return [{"role": "user", "content": prompt}]


def clean_translation(raw: str) -> str:
    """Strip quotes, code fences and a leading 'Translation:' label some models add."""
    text = raw.strip().strip("`").strip()
    text = re.sub(r"^(turkish|türkçe|translation|çeviri)\s*:\s*", "", text, flags=re.I)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1].strip()
    return text


def risk_flags(english: str) -> list[str]:
    """Which meaning-critical features the English claim has (for manual review)."""
    flags = []
    if _HEDGE.search(english):
        flags.append("hedge")
    if _NEGATION.search(english):
        flags.append("negation")
    if _NUMBER.search(english):
        flags.append("number")
    return flags


# -- consistency checks between EN claim and TR translation ----------------------------
# Modal/epistemic markers. Turkish -(y)Abil- covers both possibility ("may") and ability
# ("can"), so "can" counts on the English side; negative ability ("cannot" -> "olamaz")
# does not, so "can not help" -> "olmayabilir" (a weakened negation) is still caught.
# "associated"/"ilişkili" are left out: "inflammation-related" is also "ilişkili".
_EN_EPISTEMIC = re.compile(
    r"\b(may|might|could|can(?!\s*not\b|'t)|suggests?|likely|possibly|potential(ly)?"
    r"|probably)\b",
    re.I,
)
# Turkish potential mood (-(y)Abil-, -(y)AmAyAbil-) and hedging words. Excluded: "stabil"
# (stable, stabilize) and nouns in -bilirlik ("bulunabilirlik" = availability).
_TR_EPISTEMIC = re.compile(
    r"((?<!st)abil(?!irli)|ebil(?!irli)|mayabil|meyebil|muhtemel|olası|ihtimal|düşündür)", re.I
)
_NUMBERS = re.compile(r"\d+(?:[.,]\d+)?")


def _tr_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless I rules (plain .lower() breaks 'İ')."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _numbers(text: str) -> list[str]:
    return sorted(n.replace(",", ".") for n in _NUMBERS.findall(text))


def consistency_flags(english: str, turkish: str) -> list[str]:
    """Heuristic signs that a translation changed the meaning; for human review."""
    flags = []
    if not turkish.strip():
        return ["empty"]
    if len(_EN_EPISTEMIC.findall(english)) != len(_TR_EPISTEMIC.findall(_tr_lower(turkish))):
        flags.append("hedge_mismatch")
    if _numbers(english) != _numbers(turkish):
        flags.append("number_mismatch")
    if len(turkish) < 0.5 * len(english):
        flags.append("too_short")
    return flags
