"""Turkish claim datasets: which claims to translate, translation cache, TR splits."""

import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path

from claimlens.data.schema import VerificationExample


def claims_to_translate(
    eval_examples: Iterable[VerificationExample],
    train_examples: Sequence[VerificationExample],
    train_fraction: float,
    seed: int,
) -> tuple[list[str], set[str]]:
    """Unique claim texts to translate, evaluation claims first.

    Returns (ordered claim texts, train claims selected for the TR subset). Sampling is
    by claim text, so all evidence pairs of a selected claim end up in the TR subset.
    """
    eval_claims = sorted({ex.claim for ex in eval_examples})
    train_claims = sorted({ex.claim for ex in train_examples} - set(eval_claims))
    rng = random.Random(seed)
    k = round(len(train_claims) * train_fraction)
    selected_train = set(rng.sample(train_claims, k))
    ordered = eval_claims + sorted(selected_train)
    return ordered, selected_train


class TranslationCache:
    """Append-only JSONL: one row per English claim (resumable, last write wins)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["en"]] = row

    def get(self, english: str) -> str | None:
        row = self.rows.get(english)
        return row["tr"] if row else None

    def add(self, english: str, turkish: str, model: str, raw: str) -> None:
        row = {"en": english, "tr": turkish, "model": model, "raw": raw}
        self.rows[english] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_turkish(
    examples: Iterable[VerificationExample], translations: dict[str, str]
) -> list[VerificationExample]:
    """Copies with the claim translated; evidence stays English. Untranslated are skipped."""
    out = []
    for ex in examples:
        tr = translations.get(ex.claim)
        if tr:
            out.append(
                ex.model_copy(
                    update={"claim": tr, "lang": "tr", "example_id": f"{ex.example_id}-tr"}
                )
            )
    return out
