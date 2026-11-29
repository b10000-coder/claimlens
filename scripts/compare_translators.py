"""Translate a small set of hard claims with several models, side by side.

Picks claims with hedges, negations and numbers (where translations go wrong) and
writes a markdown table for a native speaker to judge.

Usage:
    uv run python scripts/compare_translators.py --models translategemma:4b,translategemma:12b
"""

import asyncio
import random
import time
from pathlib import Path

import typer

from claimlens.data.translate import clean_translation, risk_flags, translation_messages
from claimlens.verifier.client import LLMClient
from claimlens.verifier.evaluate import load_examples


def pick_claims(data_dir: Path, n: int, seed: int) -> list[str]:
    claims = sorted(
        {
            ex.claim
            for name in ("healthver", "scifact")
            for ex in load_examples(data_dir, name, "dev")
        }
    )
    by_flag: dict[str, list[str]] = {"hedge": [], "negation": [], "number": []}
    for c in claims:
        for f in risk_flags(c):
            by_flag[f].append(c)
    rng = random.Random(seed)
    picked: list[str] = []
    for f in by_flag:  # roughly equal share of each risk type
        pool = [c for c in by_flag[f] if c not in picked]
        picked += rng.sample(pool, min(len(pool), n // len(by_flag)))
    return picked


def main(
    models: str = "translategemma:4b,translategemma:12b,qwen3.5:4b",
    n: int = 12,
    seed: int = 0,
    base_url: str = "http://localhost:11434/v1",
    data_dir: Path = Path("data/processed"),
    out: Path = Path("reports/translation_comparison.md"),
) -> None:
    claims = pick_claims(data_dir, n, seed)
    names = [m.strip() for m in models.split(",") if m.strip()]
    results: dict[str, list[str]] = {}
    timing: dict[str, float] = {}

    for name in names:
        client = LLMClient(
            base_url=base_url,
            model=name,
            api_key="ollama",
            response_format=None,
            max_tokens=256,
            concurrency=1,
            timeout_s=600,
            extra_body={"reasoning_effort": "none"} if name.startswith("qwen") else {},
        )
        outputs = [""] * len(claims)

        def on_result(i: int, text: str, latency: float, outputs=outputs, name=name) -> None:
            outputs[i] = clean_translation(text)
            print(f"\r  {name}: {sum(bool(o) for o in outputs)}/{len(claims)}", end="")

        t0 = time.perf_counter()
        asyncio.run(client.complete_many([translation_messages(c) for c in claims], on_result))
        timing[name] = (time.perf_counter() - t0) / len(claims)
        print(f"  ({timing[name]:.1f} s/claim)")
        results[name] = outputs

    lines = [
        "# Translator comparison (EN -> TR)",
        "",
        "Claims picked for hedges, negations and numbers. Seconds per claim on the dev laptop: "
        + ", ".join(f"`{m}` {t:.1f}s" for m, t in timing.items()),
        "",
    ]
    for i, claim in enumerate(claims, start=1):
        lines += [f"### {i}. {claim}", f"*flags: {', '.join(risk_flags(claim))}*", ""]
        lines += [f"- **{m}**: {results[m][i - 1]}" for m in names]
        lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    typer.run(main)
