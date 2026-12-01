"""Structured output of the pipeline: one report per atomic claim."""

from typing import Literal

from pydantic import BaseModel

from claimlens.data.schema import Label
from claimlens.pipeline.aggregate import ClaimLabel

Route = Literal["auto", "human_review"]
# off: input taken as one claim; model: split by the decomposer; fallback: the decomposer
# returned nothing, so the input was split into sentences instead of being dropped.
Decomposition = Literal["off", "model", "fallback"]


class DocumentFinding(BaseModel):
    doc_id: str
    title: str
    label: Label
    confidence: float
    rationale: list[str]  # the evidence sentences the verifier cited


class ClaimReport(BaseModel):
    claim: str
    label: ClaimLabel
    confidence: float
    route: Route
    documents: list[DocumentFinding]


class Report(BaseModel):
    input: str
    decomposition: Decomposition = "off"
    claims: list[ClaimReport]
    timings_s: dict[str, float]
