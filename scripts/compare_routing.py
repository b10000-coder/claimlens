"""Run A vs DPO as a review-routing model: paired bootstrap over claims.

Compares error discrimination (AUROC of confidence for correct vs wrong verdicts) and
accuracy at the chosen operating point (80% coverage) on the English dev claims.
Writes reports/calibration_significance.md.
"""

import random
from collections import defaultdict
from pathlib import Path

import typer

from claimlens.data.schema import Label
from claimlens.verifier.confidence import auroc
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.parse import parse_verdict


def load(run: str, data_dir: Path, pred_dir: Path) -> dict:
    out = {}
    for ds in ("healthver", "scifact"):
        store = RawStore(pred_dir / run / f"{ds}_dev.jsonl")
        for ex in load_examples(data_dir, ds, "dev"):
            r = store.rows[ex.example_id]
            pred = (parse_verdict(r["raw"], len(ex.evidence)).label or Label.NEI).value
            conf = r["label_probs"][pred] if r.get("label_probs") else 0.0
            out[ex.example_id] = (ex.claim, pred == ex.label.value, conf)
    return out


def acc_at(run: dict, sample: list[str], coverage: float) -> float:
    kept = sorted(sample, key=lambda i: -run[i][2])[: round(coverage * len(sample))]
    return sum(run[i][1] for i in kept) / len(kept)


def main(
    run_a: str = "sft-a-en-qwen35_4b-cal",
    run_b: str = "dpo-a-qwen35_4b-cal",
    coverage: float = 0.8,
    n_boot: int = 1000,
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    out: Path = Path("reports/calibration_significance.md"),
) -> None:
    a, b = load(run_a, data_dir, pred_dir), load(run_b, data_dir, pred_dir)
    ids = sorted(a)
    clusters = defaultdict(list)
    for i in ids:
        clusters[a[i][0]].append(i)
    groups = list(clusters.values())

    def stats(sample):
        au = auroc([b[i][2] for i in sample], [b[i][1] for i in sample]) - auroc(
            [a[i][2] for i in sample], [a[i][1] for i in sample]
        )
        return au, acc_at(b, sample, coverage) - acc_at(a, sample, coverage)

    obs = stats(ids)
    rng = random.Random(0)
    boot = [
        stats([i for g in rng.choices(groups, k=len(groups)) for i in g]) for _ in range(n_boot)
    ]
    lines = [
        f"# Review routing: {run_b} vs {run_a} (paired bootstrap over {len(groups)} claims)",
        "",
        "| difference (b - a) | value | 95% CI | p |",
        "|---|---|---|---|",
    ]
    for k, name in enumerate(["AUROC (error detection)", f"accuracy at {coverage:.0%} coverage"]):
        vals = sorted(x[k] for x in boot)
        lo, hi = vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]
        p = min(1.0, 2 * min(sum(v <= 0 for v in vals), sum(v >= 0 for v in vals)) / n_boot)
        lines.append(f"| {name} | {obs[k]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.2f} |")
    lines.append("")
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
