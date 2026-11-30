"""Is the difference between two verifier runs bigger than the noise?

Pairs predictions by language-independent example id and runs a paired bootstrap that
resamples claims. Writes reports/verifier/{suite}_significance.md.

Usage:
    uv run python scripts/significance.py --suite run_b
    uv run python scripts/significance.py --suite dpo
"""

from pathlib import Path

import typer

from claimlens.data.schema import Label
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.parse import parse_verdict
from claimlens.verifier.significance import base_id, paired_bootstrap

# (question, run_a, dataset_a, run_b, dataset_b): delta = b - a
A, AX, B = "sft-a-en-qwen35_4b", "sft-a-en-qwen35_4b-xling", "sft-b-entr-qwen35_4b"
D = "dpo-a-qwen35_4b"
RUN_B = [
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
DPO = [(f"{ds}: DPO vs Run A", A, ds, D, ds) for ds in ("healthver", "scifact")] + [
    (f"{ds}: TR, DPO vs Run A", AX, f"{ds}_tr", D, f"{ds}_tr") for ds in ("healthver", "scifact")
]
SUITES = {"run_b": RUN_B, "dpo": DPO}
NEI_TO_SUP = (Label.NEI, Label.SUPPORTS)


def predictions(run: str, dataset: str, split: str, data_dir: Path, pred_dir: Path) -> dict:
    examples = load_examples(data_dir, dataset, split)
    store = RawStore(pred_dir / run / f"{dataset}_{split}.jsonl")
    out = {}
    for ex in examples:
        verdict = parse_verdict(store.rows[ex.example_id]["raw"], len(ex.evidence))
        out[base_id(ex.example_id)] = (ex.label, verdict.label or Label.NEI)
    return out


def main(
    suite: str = "run_b",
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    reports_dir: Path = Path("reports/verifier"),
    split: str = "dev",
    n_boot: int = 2000,
) -> None:
    lines = [
        f"# {suite} significance (paired bootstrap over claims, 95% CI)",
        "",
        "Delta = macro-F1(b) - macro-F1(a). Claims, not evidence pairs, are resampled.",
        "NEI→SUP: evidence was insufficient but the model said SUPPORTS (the riskiest error).",
        "",
        "| question | a | b | delta | 95% CI | p | claims | NEI→SUP a | NEI→SUP b |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for question, run_a, ds_a, run_b, ds_b in SUITES[suite]:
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
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_value']:.2f} | {r['n_clusters']} | "
            f"{sum(pa[i] == NEI_TO_SUP for i in ids)} | {sum(pb[i] == NEI_TO_SUP for i in ids)} |"
        )
        lines.append(row)
        print(row)
    lines += ["", "p < 0.05 and a CI that excludes 0: the difference is unlikely to be noise.", ""]
    out = reports_dir / f"{suite}_significance.md"
    out.write_text("\n".join(lines))
    print(f"written to {out}")


if __name__ == "__main__":
    typer.run(main)
