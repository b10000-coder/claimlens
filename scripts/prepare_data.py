"""Build processed JSONL files and the data statistics report from raw data.

Usage:
    ./scripts/download_data.sh
    uv run python scripts/prepare_data.py
"""

from pathlib import Path

import typer
from rich.console import Console

from claimlens.data import healthver, scifact
from claimlens.data.io import write_jsonl
from claimlens.data.stats import render_report

console = Console()


def main(
    raw_dir: Path = Path("data/raw"),
    out_dir: Path = Path("data/processed"),
    report_path: Path = Path("reports/data_stats.md"),
    dev_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    corpus = scifact.load_corpus(raw_dir / "scifact")
    sf_examples = scifact.load_examples(raw_dir / "scifact", corpus, dev_ratio, seed)
    sf_queries = scifact.load_retrieval_queries(raw_dir / "scifact", dev_ratio, seed)
    sf_queries_beir = scifact.load_retrieval_queries(
        raw_dir / "scifact", dev_ratio, seed, relevance="beir"
    )
    hv_examples = healthver.load_examples(raw_dir / "healthver")

    n = write_jsonl(out_dir / "scifact" / "corpus.jsonl", corpus.values())
    console.print(f"scifact corpus: {n} docs")

    for split in ("train", "dev", "test"):
        n = write_jsonl(out_dir / "scifact" / f"{split}.jsonl", sf_examples[split])
        q = write_jsonl(out_dir / "scifact" / f"queries_{split}.jsonl", sf_queries[split])
        write_jsonl(out_dir / "scifact" / f"queries_beir_{split}.jsonl", sf_queries_beir[split])
        h = write_jsonl(out_dir / "healthver" / f"{split}.jsonl", hv_examples[split])
        console.print(f"{split}: scifact {n} examples / {q} queries, healthver {h} examples")

    report = render_report({"SciFact": sf_examples, "HealthVer": hv_examples})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n")
    console.print(f"[green]report written to {report_path}[/green]")


if __name__ == "__main__":
    typer.run(main)
