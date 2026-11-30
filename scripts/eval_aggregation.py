"""Claim-level aggregation with oracle evidence (HealthVer dev, no retrieval).

HealthVer annotates ~8 abstracts per claim; 26% of dev claims have both supporting and
refuting abstracts. Gold claim label = combination of the gold document labels (see
pipeline/aggregate.py). Predictions come from an existing verifier run, so this needs no GPU.

Compared: majority vote (cannot say CONFLICTING), tau = 0 (any document decides), and tau
chosen by cross-fitting over claims (fit on one fold, apply to the other).
"""

import json
from collections import defaultdict
from pathlib import Path

import typer

from claimlens.data.schema import Label
from claimlens.pipeline.aggregate import (
    CLAIM_LABELS,
    DocVerdict,
    aggregate,
    bootstrap_delta,
    gold_claim_label,
    macro_f1,
    majority,
    per_class_f1,
)
from claimlens.training.dpo_data import assign_fold
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.parse import parse_verdict

TAUS = [round(0.05 * i, 2) for i in range(10, 20)] + [0.97, 0.99]
LABELS = [c.value for c in CLAIM_LABELS]


def load_claims(run: str, dataset: str, data_dir: Path, pred_dir: Path) -> list[dict]:
    store = RawStore(pred_dir / run / f"{dataset}_dev.jsonl")
    claims: dict[str, dict] = defaultdict(lambda: {"gold": [], "verdicts": []})
    for ex in load_examples(data_dir, dataset, "dev"):
        row = store.rows[ex.example_id]
        v = parse_verdict(row["raw"], len(ex.evidence))
        label = v.label or Label.NEI
        probs = row.get("label_probs")
        conf = probs.get(label.value, 0.0) if probs else 1.0
        c = claims[ex.claim]  # HealthVer claim_id is per pair; the claim text groups them
        c["gold"].append(ex.label)
        c["verdicts"].append(DocVerdict(ex.doc_id or ex.example_id, label, conf))
    out = []
    for claim, c in sorted(claims.items()):
        out.append(
            {
                "claim": claim,
                "fold": assign_fold(claim, 2),
                "gold": gold_claim_label(c["gold"]).value,
                "verdicts": c["verdicts"],
            }
        )
    return out


def best_tau(claims: list[dict]) -> float:
    gold = [c["gold"] for c in claims]
    return max(
        TAUS,
        key=lambda t: macro_f1(gold, [aggregate(c["verdicts"], t).value for c in claims], LABELS),
    )


def confusion(gold: list[str], pred: list[str]) -> list[str]:
    lines = ["| gold \\ pred | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for g in LABELS:
        row = [sum(gg == g and pp == p for gg, pp in zip(gold, pred, strict=True)) for p in LABELS]
        lines.append(f"| {g} | " + " | ".join(map(str, row)) + " |")
    return lines


def main(
    run: str = "sft-a-en-qwen35_4b-cal",
    dataset: str = "healthver",
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    reports_dir: Path = Path("reports"),
) -> None:
    claims = load_claims(run, dataset, data_dir, pred_dir)
    gold = [c["gold"] for c in claims]
    folds = [[c for c in claims if c["fold"] == k] for k in (0, 1)]
    taus = [best_tau(folds[1]), best_tau(folds[0])]  # tau for fold k is fit on the other fold
    systems = {
        "majority": [majority(c["verdicts"]).value for c in claims],
        "tau=0 (any document)": [aggregate(c["verdicts"], 0.0).value for c in claims],
        "tau cross-fitted": [aggregate(c["verdicts"], taus[c["fold"]]).value for c in claims],
    }
    lines = [
        f"# Claim-level aggregation, {dataset} dev, oracle evidence ({run})",
        "",
        f"{len(claims)} claims; gold: "
        + ", ".join(f"{lab} {gold.count(lab)}" for lab in LABELS)
        + f". Cross-fitted tau per fold: {taus[0]}, {taus[1]}.",
        "",
        "| system | macro-F1 (4 classes) | CONFLICTING P / R | Δ vs majority (95% CI) |",
        "|---|---|---|---|",
    ]
    report = {"run": run, "n_claims": len(claims), "taus": taus, "systems": {}}
    for name, pred in systems.items():
        pc = per_class_f1(gold, pred, LABELS)
        mf = macro_f1(gold, pred, LABELS)
        d = bootstrap_delta(gold, systems["majority"], pred, LABELS)
        conf = pc[CLAIM_LABELS[2].value]
        delta = (
            "–"
            if name == "majority"
            else (f"{d['delta']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
        )
        lines.append(
            f"| {name} | {mf:.3f} | {conf['precision']:.2f} / {conf['recall']:.2f} | {delta} |"
        )
        report["systems"][name] = {"macro_f1": mf, "per_class": pc, "vs_majority": d}
    sweep = [
        (t, macro_f1(gold, [aggregate(c["verdicts"], t).value for c in claims], LABELS))
        for t in [0.0, *TAUS]
    ]
    lines += ["", "Sweep over tau (all claims; for reading only, not for choosing):", ""]
    lines += ["| tau | " + " | ".join(str(t) for t, _ in sweep) + " |"]
    lines += ["|---" * (len(sweep) + 1) + "|"]
    lines += ["| macro-F1 | " + " | ".join(f"{f:.3f}" for _, f in sweep) + " |"]
    lines += ["", "Confusion, tau cross-fitted:", "", *confusion(gold, systems["tau cross-fitted"])]
    lines.append("")
    report["sweep"] = sweep
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "aggregation.md").write_text("\n".join(lines))
    (reports_dir / "aggregation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
