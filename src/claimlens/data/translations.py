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

    def compact(self) -> None:
        """Rewrite the file with one row per claim (drops superseded rows)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w") as f:
            for row in self.rows.values():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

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


def to_translate_test(
    examples: Iterable[VerificationExample], back: dict[str, str]
) -> list[VerificationExample]:
    """Turkish examples with the claim translated back to English (translate-test)."""
    out = []
    for ex in examples:
        en = back.get(ex.claim)
        if en:
            out.append(
                ex.model_copy(
                    update={"claim": en, "lang": "en", "example_id": f"{ex.example_id}-tt"}
                )
            )
    return out


def apply_review(cache: TranslationCache, rows: Iterable[dict]) -> dict[str, int]:
    """Write reviewed corrections (ok == "n" with corrected_tr) into the cache.

    Rows are review-sheet dicts. Returns counts; raises on malformed rows so a bad export
    is noticed instead of silently ignored.
    """
    stats = {"reviewed": 0, "ok": 0, "corrected": 0, "unreviewed": 0}
    for i, r in enumerate(rows, start=2):  # line 1 is the header
        ok = (r.get("ok") or "").strip().lower()
        if not ok:
            stats["unreviewed"] += 1
            continue
        if ok not in ("y", "n"):
            raise ValueError(f"line {i}: ok must be y or n, got {r['ok']!r}")
        if r["en"] not in cache.rows:
            raise ValueError(f"line {i}: claim not in translation cache: {r['en'][:60]!r}")
        stats["reviewed"] += 1
        if ok == "y":
            stats["ok"] += 1
            continue
        corrected = (r.get("corrected_tr") or "").strip()
        if not corrected:
            raise ValueError(f"line {i}: ok is n but corrected_tr is empty")
        reviewer = (r.get("prefilled_by") or "").strip() or "human"
        cache.add(r["en"], corrected, f"review:{reviewer}", corrected)
        stats["corrected"] += 1
    return stats
