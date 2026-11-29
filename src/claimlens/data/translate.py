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


def translation_messages(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": TRANSLATION_PROMPT.format(text=text)}]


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
# Epistemic hedges only ("can" is left out: "can not help" -> "yardımcı olamaz" is ability).
_EN_EPISTEMIC = re.compile(
    r"\b(may|might|could|suggests?|associated|likely|possibly|potential(ly)?|probably)\b", re.I
)
# Turkish potential mood (-(y)Abil-, -(y)AmAyAbil-) and hedging words.
_TR_EPISTEMIC = re.compile(
    r"(abil|ebil|mayabil|meyebil|muhtemel|olası|ilişkili|ihtimal|düşündür)", re.I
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
