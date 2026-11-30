"""Is the difference between two verifier runs bigger than the noise?

Pairs predictions by language-independent example id and runs a paired bootstrap that
resamples claims. Writes reports/verifier/run_b_significance.md.

Usage:
    uv run python scripts/significance.py
"""

from pathlib import Path

import typer

from claimlens.data.schema import Label
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.parse import parse_verdict
from claimlens.verifier.significance import base_id, paired_bootstrap

# (question, run_a, dataset_a, run_b, dataset_b): delta = b - a
A, AX, B = "sft-a-en-qwen35_4b", "sft-a-en-qwen35_4b-xling", "sft-b-entr-qwen35_4b"
COMPARISONS = [
    (f"{ds}: does TR training hurt English?", A, ds, B, ds) for ds in ("healthver", "scifact")
] + [
    q
    for ds in ("healthver", "scifact")
    for q in (
        (f"{ds}: TR, Run B vs Run A direct", AX, f"{ds}_tr", B, f"{ds}_tr"),
        (f"{ds}: TR, translate-test vs Run A direct", AX, f"{ds}_tr", AX, f"{ds}_tt"),
        (f"{ds}: TR, translate-test vs Run B", B, f"{ds}_tr", AX, f"{ds}_tt"),
        (f"{ds}: language gap, Run A TR vs EN", A, ds, AX, f"{ds}_tr"),
    )
]


def predictions(run: str, dataset: str, split: str, data_dir: Path, pred_dir: Path) -> dict:
    examples = load_examples(data_dir, dataset, split)
    store = RawStore(pred_dir / run / f"{dataset}_{split}.jsonl")
    out = {}
    for ex in examples:
        verdict = parse_verdict(store.rows[ex.example_id]["raw"], len(ex.evidence))
        out[base_id(ex.example_id)] = (ex.label, verdict.label or Label.NEI)
    return out


def main(
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    out: Path = Path("reports/verifier/run_b_significance.md"),
    split: str = "dev",
    n_boot: int = 2000,
) -> None:
    lines = [
        "# Run B significance (paired bootstrap over claims, 95% CI)",
        "",
        "Delta = macro-F1(b) - macro-F1(a). Claims, not evidence pairs, are resampled.",
        "",
        "| question | a | b | delta | 95% CI | p | claims |",
        "|---|---|---|---|---|---|---|",
    ]
    for question, run_a, ds_a, run_b, ds_b in COMPARISONS:
        pa = predictions(run_a, ds_a, split, data_dir, pred_dir)
        pb = predictions(run_b, ds_b, split, data_dir, pred_dir)
        en = {
            base_id(ex.example_id): ex.claim
            for ex in load_examples(data_dir, ds_a.split("_")[0], split)
        }
        ids = sorted(pa.keys() & pb.keys())
        r = paired_bootstrap(
            gold=[pa[i][0] for i in ids],
            pred_a=[pa[i][1] for i in ids],
            pred_b=[pb[i][1] for i in ids],
            clusters=[en[i] for i in ids],
            n_boot=n_boot,
        )
        row = (
            f"| {question} | {run_a} · {ds_a} | {run_b} · {ds_b} | {r['delta']:+.3f} | "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_value']:.2f} | {r['n_clusters']} |"
        )
        lines.append(row)
        print(row)
    lines += ["", "p < 0.05 and a CI that excludes 0: the difference is unlikely to be noise.", ""]
    out.write_text("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    typer.run(main)
