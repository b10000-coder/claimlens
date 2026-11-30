"""Translate-test baseline data: Turkish dev claims translated back to English.

The English-only model (Run A) is then evaluated on these, which is the alternative to
training on Turkish: translate the user's claim first, verify in English. Per-claim
translation latency is recorded (one request at a time, so it is not inflated by
queueing).

Writes data/processed/{name_tt}/{split}.jsonl (e.g. healthver_tt/dev.jsonl) and
reports/translate_test.md. Translations are cached in resources/ so Kaggle can rebuild
the splits with --build-only.

Usage:
    uv run python scripts/back_translate.py              # needs Ollama running
    uv run python scripts/back_translate.py --build-only
"""

import asyncio
import json
import statistics
from pathlib import Path

import typer
import yaml

from claimlens.data.io import write_jsonl
from claimlens.data.translate import back_translation_messages, clean_translation
from claimlens.data.translations import to_translate_test
from claimlens.verifier.evaluate import load_examples


def main(
    config: Path = Path("configs/data/translate_tr.yaml"),
    data_dir: Path = Path("data/processed"),
    cache_path: Path = Path("resources/translations/claims_tr_en.jsonl"),
    report_path: Path = Path("reports/translate_test.md"),
    split: str = "dev",
    concurrency: int = 1,
    build_only: bool = False,
) -> None:
    t = yaml.safe_load(config.read_text())["translator"]
    names = ["healthver_tr", "scifact_tr"]
    splits = {name: load_examples(data_dir, name, split) for name in names}
    claims = sorted({ex.claim for exs in splits.values() for ex in exs})

    rows: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["tr"]] = row
    todo = [c for c in claims if c not in rows]
    print(f"{len(claims)} Turkish {split} claims; {len(todo)} still to translate back")

    if todo and not build_only:
        from claimlens.verifier.client import LLMClient

        client = LLMClient(**{**t, "concurrency": concurrency}, response_format=None)
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        def on_result(i: int, text: str, latency: float) -> None:
            row = {"tr": todo[i], "en": clean_translation(text), "model": t["model"]}
            row["latency_s"] = round(latency, 3)
            rows[todo[i]] = row
            with cache_path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"\r  {len(rows)}/{len(claims)} ({latency:.1f}s last)", end="", flush=True)

        asyncio.run(client.complete_many([back_translation_messages(c) for c in todo], on_result))
        print()

    back = {tr: r["en"] for tr, r in rows.items() if r["en"]}
    for name, examples in splits.items():
        out_name = name.replace("_tr", "_tt")
        n = write_jsonl(data_dir / out_name / f"{split}.jsonl", to_translate_test(examples, back))
        print(f"  {out_name}/{split}: {n} examples")

    lat = sorted(r["latency_s"] for r in rows.values() if "latency_s" in r)
    if lat:
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        lines = [
            "# Translate-test: TR claim -> EN -> English-only model",
            "",
            f"Translator: `{t['model']}` via Ollama on a MacBook M1 (16 GB), one request at a",
            f"time. {len(lat)} claims translated back to English.",
            "",
            "| added latency per claim | seconds |",
            "|---|---|",
            f"| mean | {statistics.mean(lat):.2f} |",
            f"| p50 | {statistics.median(lat):.2f} |",
            f"| p95 | {p95:.2f} |",
            "",
            "Laptop CPU/GPU timing: it shows that translate-test adds a second model call per",
            "claim, not what that call would cost on a served GPU.",
            "",
        ]
        report_path.write_text("\n".join(lines))
        print(f"report written to {report_path}")


if __name__ == "__main__":
    typer.run(main)
