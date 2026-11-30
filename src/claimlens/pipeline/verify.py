"""Verify (claim, document) pairs in one batch against the served verifier."""

import asyncio
from dataclasses import dataclass

from claimlens.data.schema import Document, Label
from claimlens.verifier.client import LLMClient
from claimlens.verifier.confidence import apply_temperature, label_distribution
from claimlens.verifier.parse import parse_verdict
from claimlens.verifier.prompt import build_messages


@dataclass
class PairResult:
    label: Label
    confidence: float  # calibrated probability of `label`; 0.0 if log-probs were missing
    rationale_ids: list[int]


class DocumentVerifier:
    """Wraps LLMClient; `temperature` is the fitted calibration temperature (1.0 = raw)."""

    def __init__(self, client: LLMClient, temperature: float = 1.0) -> None:
        self.client = client
        self.temperature = temperature

    def __call__(self, pairs: list[tuple[str, Document]]) -> list[PairResult]:
        raw: dict[int, str] = {}
        probs: dict[int, dict[str, float] | None] = {}

        def on_logprobs(i: int, tokens: list) -> None:
            probs[i] = label_distribution(tokens)

        def on_result(i: int, text: str, latency: float) -> None:
            raw[i] = text

        batch = [build_messages(c, d.sentences, self.client.prompt_variant) for c, d in pairs]
        asyncio.run(self.client.complete_many(batch, on_result, on_logprobs))
        out = []
        for i, (_, doc) in enumerate(pairs):
            v = parse_verdict(raw[i], len(doc.sentences))
            label = v.label or Label.NEI
            p = probs.get(i)
            conf = apply_temperature(p, self.temperature)[label.value] if p else 0.0
            out.append(PairResult(label, conf, v.rationale_ids))
        return out
