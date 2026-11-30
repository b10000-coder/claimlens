"""Apply the translation review sheet to the translation cache and report quality.

Rows marked ok=n get their corrected_tr written into the cache (tagged with who
reviewed them). The random rows give an unbiased estimate of how often an unflagged
translation keeps the meaning. Afterwards rebuild the Turkish splits with:
    uv run python scripts/translate_claims.py --build-only
"""

import csv
import math
from pathlib import Path

import typer

from claimlens.data.translations import TranslationCache, apply_review


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main(
    review_path: Path = Path("annotations/translation_review_tr.csv"),
    cache_path: Path = Path("resources/translations/claims_tr.jsonl"),
    report_path: Path = Path("reports/translation_review.md"),
) -> None:
    with review_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cache = TranslationCache(cache_path)
    stats = apply_review(cache, rows)
    cache.compact()

    lines = ["# Translation review (EN -> TR claims)", ""]
    reviewers = sorted({(r.get("prefilled_by") or "").strip() or "human" for r in rows})
    lines += [f"Reviewer(s): {', '.join(reviewers)}.", ""]
    lines += [
        "| group | rows | meaning kept | corrected | share kept | 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    groups = sorted({r["reason"] for r in rows})
    for reason in groups:
        g = [r for r in rows if r["reason"] == reason and (r.get("ok") or "").strip()]
        k = sum(r["ok"].strip().lower() == "y" for r in g)
        lo, hi = wilson(k, len(g))
        share = k / len(g) if g else 0.0
        lines.append(
            f"| {reason} | {len(g)} | {k} | {len(g) - k} | {share:.0%} | {lo:.0%}-{hi:.0%} |"
        )
    lines += [
        "",
        "`flagged`: failed an automatic consistency check. `random`: uniform sample of",
        "translations that passed the checks (estimates the quality of unreviewed ones).",
        "`eval:*`: every remaining claim of the evaluation splits.",
        "",
    ]
    report_path.write_text("\n".join(lines))
    print(stats)
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
