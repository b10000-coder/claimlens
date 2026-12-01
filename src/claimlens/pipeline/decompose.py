"""Split a free-text answer into atomic, self-contained claims with an instruction model."""

import json
import logging
import re

from openai import OpenAI

DECOMPOSE_PROMPT = """Split the text into atomic factual claims that can each be checked against \
scientific literature.

Rules:
- One fact per claim. Split sentences that join several facts.
- Each claim must stand alone: replace pronouns and references with the full names.
- Keep the original meaning, including hedges ("may", "is associated with") and negations.
- Keep the language of the text.
- Skip opinions, advice, greetings and questions.

Return JSON: {"claims": ["...", "..."]}. Return {"claims": []} if there is nothing to check.

Text:
"""

log = logging.getLogger(__name__)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def split_sentences(text: str) -> list[str]:
    """Fallback when the model returns nothing: one claim per sentence (never drop input)."""
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {"type": "string"}}},
    "required": ["claims"],
    "additionalProperties": False,
}


def parse_claims(raw: str) -> list[str]:
    """Claims from the model output; tolerant to text around the JSON object."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return []
    try:
        claims = json.loads(m.group(0)).get("claims", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    seen, out = set(), []
    for c in claims:
        if isinstance(c, str) and (c := c.strip()) and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out


class Decomposer:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        max_tokens: int = 512,
        timeout_s: float = 120.0,
        extra_body: dict | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)

    def __call__(self, text: str) -> list[str]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": DECOMPOSE_PROMPT + text}],
            temperature=0.0,
            max_tokens=self.max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "claims", "schema": CLAIMS_SCHEMA, "strict": True},
            },
            extra_body=self.extra_body,
        )
        raw = resp.choices[0].message.content or ""
        claims = parse_claims(raw)
        if not claims:
            log.warning("decomposer returned no claims; raw output: %r", raw[:500])
        return claims


# ---- evaluation helpers -------------------------------------------------------------------
_TOKEN = re.compile(r"\w+")


def token_f1(a: str, b: str) -> float:
    ta, tb = _TOKEN.findall(a.lower()), _TOKEN.findall(b.lower())
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    if common == 0:
        return 0.0
    p, r = common / len(tb), common / len(ta)
    return 2 * p * r / (p + r)


def match_claims(gold: list[str], pred: list[str], threshold: float = 0.6) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by token F1 (best pairs first); returns (gold_i, pred_j)."""
    scored = sorted(
        ((token_f1(g, p), i, j) for i, g in enumerate(gold) for j, p in enumerate(pred)),
        reverse=True,
    )
    used_g, used_p, out = set(), set(), []
    for f, i, j in scored:
        if f < threshold:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            out.append((i, j))
    return sorted(out)
