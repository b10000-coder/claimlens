"""HealthVer loader.

Raw format: CSV with columns id, evidence, claim, label, topic_ip, question.
Labels: Supports / Refutes / Neutral. Evidence is a passage with no source document
and no sentence-level rationale annotation, so rationale_ids is None (unknown).
"""

import csv
from pathlib import Path

from claimlens.data.schema import Label, Split, VerificationExample

LABEL_MAP = {"Supports": Label.SUPPORTS, "Refutes": Label.REFUTES, "Neutral": Label.NEI}
SPLITS: tuple[Split, ...] = ("train", "dev", "test")


def load_split(raw_dir: Path, split: Split) -> list[VerificationExample]:
    path = raw_dir / "data" / f"healthver_{split}.csv"
    examples = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            examples.append(
                VerificationExample(
                    example_id=f"healthver-{split}-{row['id']}",
                    source="healthver",
                    split=split,
                    claim_id=row["id"],
                    claim=row["claim"].strip(),
                    evidence=[row["evidence"].strip()],
                    rationale_ids=None,
                    topic_id=row["topic_ip"],
                    label=LABEL_MAP[row["label"].strip()],
                )
            )
    return examples


def load_examples(raw_dir: Path) -> dict[Split, list[VerificationExample]]:
    return {split: load_split(raw_dir, split) for split in SPLITS}
