"""Prompt and output schema for the claim verifier."""

SYSTEM_PROMPT = (
    "You are a biomedical fact-checking assistant. Decide whether the evidence supports "
    "the claim, refutes it, or does not give enough information. Use only the evidence "
    "provided, not outside knowledge."
)

USER_TEMPLATE = """Claim: {claim}

Evidence (numbered sentences):
{evidence}

Answer with a JSON object with these keys, in this order:
- "rationale": list of the sentence numbers that justify your verdict (empty list for NEI)
- "explanation": one short sentence
- "label": "SUPPORTS", "REFUTES" or "NEI"

Use NEI when the evidence is related to the claim but does not clearly support or refute it."""

# Rationale and explanation come before the label so the model commits to evidence
# before the verdict. With schema-guided decoding the key order is enforced.
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "array", "items": {"type": "integer"}},
        "explanation": {"type": "string"},
        "label": {"type": "string", "enum": ["SUPPORTS", "REFUTES", "NEI"]},
    },
    "required": ["rationale", "explanation", "label"],
    "additionalProperties": False,
}


def format_evidence(sentences: list[str]) -> str:
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))


def build_messages(claim: str, sentences: list[str]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(claim=claim, evidence=format_evidence(sentences)),
        },
    ]
