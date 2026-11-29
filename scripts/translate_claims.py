"""Translate claims EN -> TR, build Turkish splits and a review sheet.

Resumable: translations are cached; re-running only translates what is missing.
Evaluation claims are translated before train claims.

Usage:
    uv run python scripts/translate_claims.py --config configs/data/translate_tr.yaml
    uv run python scripts/translate_claims.py --config ... --build-only   # no model calls
"""

import asyncio
import csv
import random
from collections import Counter
from pathlib import Path

import typer
import yaml
from rich.console import Console

from claimlens.data.io import write_jsonl
from claimlens.data.translate import (
    clean_translation,
    consistency_flags,
    risk_flags,
    translation_messages,
)
from claimlens.data.translations import TranslationCache, claims_to_translate, to_turkish
from claimlens.verifier.evaluate import load_examples

console = Console()


def main(
    config: Path = Path("configs/data/translate_tr.yaml"),
    data_dir: Path = Path("data/processed"),
    cache_path: Path = Path("data/processed/translations/claims_tr.jsonl"),
    review_path: Path = Path("annotations/translation_review_tr.csv"),
    report_path: Path = Path("reports/translation_qa.md"),
    build_only: bool = False,
) -> None:
    cfg = yaml.safe_load(config.read_text())
    seed = cfg["seed"]
    splits = {
        name: {s: load_examples(data_dir, name, s) for s in [*cfg["eval_splits"], "train"]}
        for name in cfg["datasets"]
    }
    eval_examples = [ex for name in splits for s in cfg["eval_splits"] for ex in splits[name][s]]
    train_examples = [ex for name in splits for ex in splits[name]["train"]]
    ordered, selected_train = claims_to_translate(
        eval_examples, train_examples, cfg["train_fraction"], seed
    )
    cache = TranslationCache(cache_path)
    todo = [c for c in ordered if cache.get(c) is None]
    console.print(
        f"{len(ordered)} unique claims ({len(ordered) - len(selected_train)} eval, "
        f"{len(selected_train)} train); {len(todo)} still to translate"
    )

    # -- translate ---------------------------------------------------------------------
    if todo and not build_only:
        from claimlens.verifier.client import LLMClient

        t = cfg["translator"]
        client = LLMClient(**t, response_format=None)
        done = 0

        def on_result(i: int, text: str, latency: float) -> None:
            nonlocal done
            cache.add(todo[i], clean_translation(text), t["model"], text)
            done += 1
            print(f"\r  translated {done}/{len(todo)} ({latency:.1f}s last)", end="", flush=True)

        asyncio.run(client.complete_many([translation_messages(c) for c in todo], on_result))
        print()

    # -- build TR splits -----------------------------------------------------------------
    translations = {c: cache.get(c) for c in ordered if cache.get(c)}
    for name in splits:
        for s, examples in splits[name].items():
            if s == "train":
                examples = [ex for ex in examples if ex.claim in selected_train]
            n = write_jsonl(
                data_dir / f"{name}_tr" / f"{s}.jsonl", to_turkish(examples, translations)
            )
            console.print(f"  {name}_tr/{s}: {n} examples")

    # -- QA: flags, review sheet, report -----------------------------------------------
    rows = []
    for en, tr in translations.items():
        flags = consistency_flags(en, tr)
        rows.append(
            {"en": en, "tr": tr, "flags": ";".join(flags), "risk": ";".join(risk_flags(en))}
        )
    flagged = [r for r in rows if r["flags"]]
    rng = random.Random(seed)
    unflagged = [r for r in rows if not r["flags"]]
    sample = rng.sample(unflagged, min(cfg["review_sample"], len(unflagged)))

    review_path.parent.mkdir(parents=True, exist_ok=True)
    if review_path.exists():
        console.print(f"[yellow]{review_path} exists, not overwriting (it may hold edits)[/yellow]")
    else:
        with review_path.open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["reason", "en", "tr", "flags", "risk", "ok", "corrected_tr"]
            )
            w.writeheader()
            for r in flagged:
                w.writerow({"reason": "flagged", **r, "ok": "", "corrected_tr": ""})
            for r in sample:
                w.writerow({"reason": "random", **r, "ok": "", "corrected_tr": ""})
        console.print(
            f"review sheet: {review_path} ({len(flagged)} flagged + {len(sample)} random)"
        )

    counts = Counter(f for r in rows for f in r["flags"].split(";") if f)
    lines = [
        "# Translation QA (EN -> TR claims)",
        "",
        f"Translator: `{cfg['translator']['model']}`. {len(translations)} of {len(ordered)} "
        "claims translated.",
        "",
        "| check | flagged | share |",
        "|---|---|---|",
    ]
    for flag in ("hedge_mismatch", "number_mismatch", "too_short", "empty"):
        lines.append(f"| {flag} | {counts[flag]} | {counts[flag] / max(len(rows), 1):.1%} |")
    lines += ["", f"Any flag: {len(flagged)} ({len(flagged) / max(len(rows), 1):.1%})", ""]
    report_path.write_text("\n".join(lines))
    console.print(f"[green]report written to {report_path}[/green]")


if __name__ == "__main__":
    typer.run(main)
