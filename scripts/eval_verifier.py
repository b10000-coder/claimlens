"""Evaluate an LLM verifier on HealthVer / SciFact.

Usage:
    uv run python scripts/eval_verifier.py --config configs/verifier/zeroshot_ollama.yaml
    uv run python scripts/eval_verifier.py --config ... --score-only   # re-parse cached outputs
"""

import json
from pathlib import Path

import typer
import yaml
from rich.console import Console

from claimlens.verifier.evaluate import RawStore, generate, load_examples, score

console = Console()


def render(run_name: str, model: str, results: dict[str, dict]) -> str:
    lines = [
        f"# Verifier results: `{run_name}`",
        "",
        f"Model: `{model}`. Unparseable outputs are counted as NEI.",
        "",
        "| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered "
        "| failed | rationale F1 | latency p50 s | latency p95 s |",
        "|---|" + "---|" * 12,
    ]
    for key, m in results.items():
        rat = f"{m['rationale']['f1']:.3f}" if "rationale" in m else "–"
        lines.append(
            f"| {key} | {m['n']} | {m['macro_f1']:.3f} | {m['accuracy']:.3f} "
            f"| {m['SUPPORTS_f1']:.3f} | {m['REFUTES_f1']:.3f} | {m['NEI_f1']:.3f} "
            f"| {m['status_ok']:.1%} | {m['status_recovered']:.1%} | {m['status_failed']:.1%} "
            f"| {rat} | {m['latency_p50_s']:.2f} | {m['latency_p95_s']:.2f} |"
        )
    lines += ["", "## Confusion matrices (rows = gold, columns = predicted)", ""]
    for key, m in results.items():
        labels = list(m["confusion"])
        lines += [f"**{key}**", "", "| gold \\ pred | " + " | ".join(labels) + " |"]
        lines.append("|---|" + "---|" * len(labels))
        for g in labels:
            lines.append(f"| {g} | " + " | ".join(str(m["confusion"][g][p]) for p in labels) + " |")
        lines.append("")
    return "\n".join(lines)


def main(
    config: Path = Path("configs/verifier/zeroshot_ollama.yaml"),
    data_dir: Path = Path("data/processed"),
    outputs_dir: Path = Path("outputs/predictions"),
    reports_dir: Path = Path("reports/verifier"),
    score_only: bool = False,
) -> None:
    cfg = yaml.safe_load(config.read_text())
    run = cfg["run_name"]
    client = None
    if not score_only:
        from claimlens.verifier.client import LLMClient

        client = LLMClient(**cfg["model"])

    results = {}
    for ds in cfg["datasets"]:
        key = f"{ds['name']}/{ds['split']}"
        examples = load_examples(data_dir, ds["name"], ds["split"], ds.get("limit"))
        store = RawStore(outputs_dir / run / f"{ds['name']}_{ds['split']}.jsonl")
        console.print(f"[bold]{key}[/bold]: {len(examples)} examples")
        if client is not None:
            generate(client, examples, store)
        missing = [ex.example_id for ex in examples if ex.example_id not in store.rows]
        if missing:
            console.print(f"[red]{len(missing)} examples have no output yet, skipping[/red]")
            continue
        results[key] = m = score(examples, store)
        console.print(
            f"  macro-F1={m['macro_f1']:.3f} acc={m['accuracy']:.3f} "
            f"parse_ok={m['status_ok']:.1%} failed={m['status_failed']:.1%}"
        )

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{run}.json").write_text(json.dumps(results, indent=2) + "\n")
    (reports_dir / f"{run}.md").write_text(render(run, cfg["model"]["model"], results))
    console.print(f"[green]report written to {reports_dir / f'{run}.md'}[/green]")


if __name__ == "__main__":
    typer.run(main)
