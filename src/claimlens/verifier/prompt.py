"""Prompts and output schemas for the claim verifier.

Two variants:
    zeroshot  rationale + one-sentence explanation + label (base models)
    sft       rationale + label only (fine-tuned models). The explanation shown to
              users is the selected evidence sentences themselves, which is faithful
              by construction and measurable (rationale F1).
Training and inference must use the same variant.
"""

from typing import Literal

PromptVariant = Literal["zeroshot", "sft"]

SYSTEM_PROMPT = (
    "You are a biomedical fact-checking assistant. Decide whether the evidence supports "
    "the claim, refutes it, or does not give enough information. Use only the evidence "
    "provided, not outside knowledge."
)

_KEYS: dict[str, str] = {
    "zeroshot": (
        '- "rationale": list of the sentence numbers that justify your verdict '
        "(empty list for NEI)\n"
        '- "explanation": one short sentence\n'
        '- "label": "SUPPORTS", "REFUTES" or "NEI"'
    ),
    "sft": (
        '- "rationale": list of the sentence numbers that justify your verdict '
        "(empty list for NEI)\n"
        '- "label": "SUPPORTS", "REFUTES" or "NEI"'
    ),
}

USER_TEMPLATE = """Claim: {claim}

Evidence (numbered sentences):
{evidence}

Answer with a JSON object with these keys, in this order:
{keys}

Use NEI when the evidence is related to the claim but does not clearly support or refute it."""


def verdict_schema(variant: PromptVariant = "zeroshot") -> dict:
    """JSON schema for schema-guided decoding. Rationale comes before the label so the
    model commits to evidence before the verdict; key order is enforced by the server."""
    properties: dict = {"rationale": {"type": "array", "items": {"type": "integer"}}}
    if variant == "zeroshot":
        properties["explanation"] = {"type": "string"}
    properties["label"] = {"type": "string", "enum": ["SUPPORTS", "REFUTES", "NEI"]}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


VERDICT_SCHEMA = verdict_schema("zeroshot")  # backwards compatible name


def format_evidence(sentences: list[str]) -> str:
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))


def build_messages(
    claim: str, sentences: list[str], variant: PromptVariant = "zeroshot"
) -> list[dict[str, str]]:
    if variant not in _KEYS:
        raise ValueError(f"unknown prompt variant: {variant}")
    user = USER_TEMPLATE.format(
        claim=claim, evidence=format_evidence(sentences), keys=_KEYS[variant]
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
