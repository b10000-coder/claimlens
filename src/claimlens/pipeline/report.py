"""Structured output of the pipeline: one report per atomic claim."""

from typing import Literal

from pydantic import BaseModel

from claimlens.data.schema import Label
from claimlens.pipeline.aggregate import ClaimLabel

Route = Literal["auto", "human_review"]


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
    claims: list[ClaimReport]
    timings_s: dict[str, float]
