"""Build DPO preference pairs from the cross-fitted models' held-out predictions.

Reads outputs/predictions/sft-cf{k}/{name}_f{k}_train.jsonl (model k never saw fold k),
writes resources/dpo/pairs.jsonl (tracked, Kaggle reads it) and reports/dpo_pairs.md.
"""

import json
from collections import Counter
from pathlib import Path

import typer

from claimlens.training.dpo_data import build_pairs
from claimlens.verifier.evaluate import RawStore, load_examples


def main(
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    out: Path = Path("resources/dpo/pairs.jsonl"),
    report: Path = Path("reports/dpo_pairs.md"),
    k: int = 2,
) -> None:
    pairs, totals = [], Counter()
    for fold in range(k):
        for name in ("healthver", "scifact"):
            ds = f"{name}_f{fold}"
            examples = load_examples(data_dir, ds, "train")
            store = RawStore(pred_dir / f"sft-cf{fold}" / f"{ds}_train.jsonl")
            raw = {i: r["raw"] for i, r in store.rows.items()}
            new = build_pairs(examples, raw)
            totals[name] += len(examples)
            for p in new:
                p["dataset"] = name
            pairs += new
            print(f"{ds}: {len(examples)} examples, {len(new)} mistakes")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    by_type = Counter((p["dataset"], p["error"]) for p in pairs)
    lines = [
        "# DPO preference pairs (cross-fitted held-out mistakes)",
        "",
        f"{len(pairs)} pairs from {sum(totals.values())} train examples "
        f"({len(pairs) / max(sum(totals.values()), 1):.1%} held-out error rate).",
        "",
        "| dataset | gold -> predicted | pairs |",
        "|---|---|---|",
    ]
    for (ds, err), n in sorted(by_type.items(), key=lambda x: -x[1]):
        lines.append(f"| {ds} | {err} | {n} |")
    lines.append("")
    report.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
