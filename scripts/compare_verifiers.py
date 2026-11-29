"""Combine several verifier reports into one comparison table.

Usage:
    uv run python scripts/compare_verifiers.py zeroshot-phi4_mini zeroshot-qwen35_4b ...
"""

import json
from pathlib import Path

import typer

COLS = [
    ("macro_f1", "macro-F1"),
    ("accuracy", "acc"),
    ("SUPPORTS_f1", "F1 SUP"),
    ("REFUTES_f1", "F1 REF"),
    ("NEI_f1", "F1 NEI"),
    ("status_ok", "parse ok"),
]


def main(
    runs: list[str],
    reports_dir: Path = Path("reports/verifier"),
    out: Path = Path("reports/verifier/zeroshot_comparison.md"),
) -> None:
    reports = {}
    for run in runs:
        path = reports_dir / f"{run}.json"
        if path.exists():
            reports[run] = json.loads(path.read_text())
        else:
            print(f"missing: {path}")

    datasets = sorted({ds for r in reports.values() for ds in r})
    lines = ["# Zero-shot verifier comparison", ""]
    for ds in datasets:
        lines += [
            f"### {ds}",
            "",
            "| run | n | " + " | ".join(c for _, c in COLS) + " | rationale F1 | p50 s |",
            "|---|---|" + "---|" * (len(COLS) + 2),
        ]
        for run, r in reports.items():
            if ds not in r:
                continue
            m = r[ds]
            vals = " | ".join(f"{m[k]:.3f}" for k, _ in COLS)
            rat = f"{m['rationale']['f1']:.3f}" if "rationale" in m else "–"
            lines.append(f"| {run} | {m['n']} | {vals} | {rat} | {m['latency_p50_s']:.2f} |")
        lines.append("")
    out.write_text("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    typer.run(main)
