"""SciFact loader.

Raw format: https://github.com/allenai/scifact/blob/master/doc/data.md
Official test labels are not public, so:
    our test = official dev
    our train/dev = official train, split by claim (deterministic)
"""

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from claimlens.data.schema import Document, Label, RetrievalQuery, Split, VerificationExample

LABEL_MAP = {"SUPPORT": Label.SUPPORTS, "CONTRADICT": Label.REFUTES}


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_corpus(raw_dir: Path) -> dict[str, Document]:
    corpus: dict[str, Document] = {}
    for row in _read_jsonl(raw_dir / "corpus.jsonl"):
        doc = Document(
            doc_id=str(row["doc_id"]),
            title=row["title"],
            sentences=row["abstract"],
            source="scifact",
        )
        corpus[doc.doc_id] = doc
    return corpus


def _split_claims(raw_dir: Path, dev_ratio: float, seed: int) -> dict[Split, list[dict]]:
    official_train = list(_read_jsonl(raw_dir / "claims_train.jsonl"))
    official_dev = list(_read_jsonl(raw_dir / "claims_dev.jsonl"))

    ids = sorted(c["id"] for c in official_train)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_dev = round(len(ids) * dev_ratio)
    dev_ids = set(ids[:n_dev])

    return {
        "train": [c for c in official_train if c["id"] not in dev_ids],
        "dev": [c for c in official_train if c["id"] in dev_ids],
        "test": official_dev,
    }


def _claim_to_examples(
    claim: dict, split: Split, corpus: dict[str, Document]
) -> Iterator[VerificationExample]:
    claim_id = str(claim["id"])
    evidence: dict[str, list[dict]] = claim.get("evidence", {})

    # Docs with gold rationales -> SUPPORTS / REFUTES.
    # Cited docs without rationales -> NEI (standard SciFact practice).
    doc_ids = list(evidence) + [
        str(d) for d in claim.get("cited_doc_ids", []) if str(d) not in evidence
    ]

    for doc_id in doc_ids:
        doc = corpus.get(doc_id)
        if doc is None:
            continue
        rationales = evidence.get(doc_id, [])
        if rationales:
            # All rationale sets within one abstract share a label.
            label = LABEL_MAP[rationales[0]["label"]]
            rationale_ids = sorted({i for r in rationales for i in r["sentences"]})
        else:
            label = Label.NEI
            rationale_ids = []

        yield VerificationExample(
            example_id=f"scifact-{split}-{claim_id}-{doc_id}",
            source="scifact",
            split=split,
            claim_id=claim_id,
            claim=claim["claim"],
            evidence=doc.sentences,
            rationale_ids=rationale_ids,
            doc_id=doc_id,
            label=label,
        )


def load_examples(
    raw_dir: Path, corpus: dict[str, Document], dev_ratio: float = 0.1, seed: int = 42
) -> dict[Split, list[VerificationExample]]:
    splits = _split_claims(raw_dir, dev_ratio, seed)
    return {
        split: [ex for c in claims for ex in _claim_to_examples(c, split, corpus)]
        for split, claims in splits.items()
    }


def load_retrieval_queries(
    raw_dir: Path,
    dev_ratio: float = 0.1,
    seed: int = 42,
    relevance: Literal["evidence", "beir"] = "evidence",
) -> dict[Split, list[RetrievalQuery]]:
    """Claims with their relevant documents.

    relevance="evidence": only docs with gold rationales; NEI-only claims are dropped.
        This is what the verification pipeline needs.
    relevance="beir": evidence docs + cited docs, all claims kept.
        Matches the BEIR SciFact test set, for comparison with published numbers.
    """

    def relevant(claim: dict) -> list[str]:
        docs = set(claim.get("evidence", {}))
        if relevance == "beir":
            docs |= {str(d) for d in claim.get("cited_doc_ids", [])}
        return sorted(docs)

    splits = _split_claims(raw_dir, dev_ratio, seed)
    return {
        split: [
            RetrievalQuery(
                claim_id=str(c["id"]),
                claim=c["claim"],
                split=split,
                relevant_doc_ids=relevant(c),
            )
            for c in claims
            if relevant(c)
        ]
        for split, claims in splits.items()
    }
