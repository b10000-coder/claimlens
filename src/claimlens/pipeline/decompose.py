"""Split a free-text answer into atomic, self-contained claims with an instruction model."""

import json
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
        return parse_claims(resp.choices[0].message.content or "")
