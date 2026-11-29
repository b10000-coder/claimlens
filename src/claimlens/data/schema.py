"""Unified data schema shared by all datasets."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Source = Literal["scifact", "healthver"]
Split = Literal["train", "dev", "test"]
Lang = Literal["en", "tr"]


class Label(StrEnum):
    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NEI = "NEI"  # not enough info


class Document(BaseModel):
    """A retrievable evidence document (an abstract split into sentences)."""

    doc_id: str
    title: str
    sentences: list[str] = Field(min_length=1)
    source: Source


class VerificationExample(BaseModel):
    """One (claim, evidence) pair with a gold label."""

    example_id: str
    source: Source
    split: Split
    claim_id: str
    claim: str = Field(min_length=1)
    lang: Lang = "en"
    evidence: list[str] = Field(min_length=1)
    # Indices into `evidence` that are gold rationale sentences.
    # None  -> unknown (dataset has no sentence-level annotation, e.g. HealthVer)
    # []    -> known to have no rationale (NEI)
    rationale_ids: list[int] | None = None
    doc_id: str | None = None
    topic_id: str | None = None
    label: Label

    @model_validator(mode="after")
    def _check_rationales(self) -> "VerificationExample":
        if self.rationale_ids is None:
            return self
        if any(i < 0 or i >= len(self.evidence) for i in self.rationale_ids):
            raise ValueError(f"{self.example_id}: rationale index out of range")
        if self.label == Label.NEI and self.rationale_ids:
            raise ValueError(f"{self.example_id}: NEI example cannot have rationales")
        if self.label != Label.NEI and not self.rationale_ids:
            raise ValueError(f"{self.example_id}: labeled example needs rationales")
        return self


class RetrievalQuery(BaseModel):
    """A claim with its gold relevant documents (for retrieval evaluation)."""

    claim_id: str
    claim: str
    split: Split
    relevant_doc_ids: list[str] = Field(min_length=1)
