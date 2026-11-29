"""Robust parsing of model outputs into verdicts.

status:
    ok        valid JSON with a recognised label
    recovered JSON broken, but a label was found in the text
    failed    no label found
"""

import json
import re
from typing import Literal

from pydantic import BaseModel

from claimlens.data.schema import Label

LABEL_SYNONYMS = {
    "SUPPORTS": Label.SUPPORTS,
    "SUPPORT": Label.SUPPORTS,
    "SUPPORTED": Label.SUPPORTS,
    "TRUE": Label.SUPPORTS,
    "REFUTES": Label.REFUTES,
    "REFUTE": Label.REFUTES,
    "REFUTED": Label.REFUTES,
    "CONTRADICT": Label.REFUTES,
    "CONTRADICTS": Label.REFUTES,
    "CONTRADICTED": Label.REFUTES,
    "FALSE": Label.REFUTES,
    "NEI": Label.NEI,
    "NOT ENOUGH INFO": Label.NEI,
    "NOT_ENOUGH_INFO": Label.NEI,
    "NOT ENOUGH INFORMATION": Label.NEI,
    "NEUTRAL": Label.NEI,
    "INSUFFICIENT": Label.NEI,
    "UNKNOWN": Label.NEI,
}
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)
_LABEL_IN_TEXT = re.compile(r'"?label"?\s*[:=]\s*"?([A-Za-z_ ]+?)"?\s*[,}\n]', re.IGNORECASE)


class Verdict(BaseModel):
    label: Label | None
    rationale_ids: list[int] = []
    explanation: str = ""
    status: Literal["ok", "recovered", "failed"]


def normalize_label(value: object) -> Label | None:
    if not isinstance(value, str):
        return None
    return LABEL_SYNONYMS.get(value.strip().upper().replace("-", " "))


def _clean_rationale(value: object, n_sentences: int) -> list[int]:
    if not isinstance(value, list):
        return []
    ids = set()
    for v in value:
        try:
            i = int(v)
        except (TypeError, ValueError):
            continue
        if 0 <= i < n_sentences:
            ids.add(i)
    return sorted(ids)


def _extract_json(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_verdict(raw: str, n_sentences: int) -> Verdict:
    text = _FENCE.sub("", _THINK.sub("", raw or "")).strip()

    obj = _extract_json(text)
    if obj is not None:
        label = normalize_label(obj.get("label"))
        if label is not None:
            rationale = (
                [] if label == Label.NEI else _clean_rationale(obj.get("rationale"), n_sentences)
            )
            return Verdict(
                label=label,
                rationale_ids=rationale,
                explanation=str(obj.get("explanation", "")),
                status="ok",
            )

    match = _LABEL_IN_TEXT.search(text)
    label = normalize_label(match.group(1)) if match else None
    if label is None:
        # last resort: a bare label anywhere, only if exactly one kind appears
        found = {LABEL_SYNONYMS[w] for w in re.findall(r"\b(SUPPORTS|REFUTES|NEI)\b", text.upper())}
        label = found.pop() if len(found) == 1 else None
    if label is not None:
        return Verdict(label=label, status="recovered")
    return Verdict(label=None, status="failed")
