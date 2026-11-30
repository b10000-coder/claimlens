"""Second translation pass for claims whose certainty changed (hedge_mismatch).

Re-translates them with an explicit keep-the-modality instruction and keeps the new
translation only if it fixes the hedge and adds no new flag. Everything else is left for the
human review sheet.

Usage:
    uv run python scripts/retranslate_flagged.py --limit 15 --dry-run   # try a few first
    uv run python scripts/retranslate_flagged.py                        # all flagged
"""

import asyncio
from pathlib import Path

import typer
import yaml

from claimlens.data.translate import clean_translation, consistency_flags, translation_messages
from claimlens.data.translations import TranslationCache


def main(
    config: Path = Path("configs/data/translate_tr.yaml"),
    cache_path: Path = Path("data/processed/translations/claims_tr.jsonl"),
    limit: int = 0,
    dry_run: bool = False,
) -> None:
    t = yaml.safe_load(config.read_text())["translator"]
    cache = TranslationCache(cache_path)
    todo = [
        en for en, row in cache.rows.items() if "hedge_mismatch" in consistency_flags(en, row["tr"])
    ]
    print(f"{len(todo)} claims with hedge_mismatch")
    if limit:
        todo = todo[:limit]

    from claimlens.verifier.client import LLMClient

    client = LLMClient(**t, response_format=None)
    fixed = still = 0

    def on_result(i: int, text: str, latency: float) -> None:
        nonlocal fixed, still
        en, old = todo[i], cache.get(todo[i])
        new = clean_translation(text)
        new_flags = set(consistency_flags(en, new))
        # fixed the hedge and introduced no new problem (e.g. a dropped number)
        ok = "hedge_mismatch" not in new_flags and new_flags <= set(consistency_flags(en, old))
        fixed, still = fixed + ok, still + (not ok)
        if dry_run:
            print(f"\nEN : {en}\nOLD: {old}\nNEW: {new}\n{'FIXED' if ok else 'still flagged'}")
        else:
            if ok:
                cache.add(en, new, f"{t['model']}+modality", text)
            print(f"\r  {fixed + still}/{len(todo)}  fixed {fixed}  still flagged {still}", end="")

    messages = [translation_messages(en, keep_modality=True) for en in todo]
    asyncio.run(client.complete_many(messages, on_result))
    print(
        f"\nfixed {fixed}, still flagged {still}" + (" (dry run, nothing saved)" if dry_run else "")
    )


if __name__ == "__main__":
    typer.run(main)
