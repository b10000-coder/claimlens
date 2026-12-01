"""Final report on the held-out test sets, with every setting frozen on dev.

Reads predictions already produced on Kaggle (notebooks/kaggle/10_final_test.ipynb):
  outputs/predictions/final-test-w8a8/{dataset}_test.jsonl   verifier, oracle evidence
  reports/pipeline_test/open_domain.json                      full pipeline, SciFact test
and the dev predictions of the same served model (sft-a-w8a8-cal) for comparison.

    uv run python scripts/final_test.py
"""

import json
import random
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
from claimlens.verifier.confidence import apply_temperature, auroc, ece
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.metrics import classification_metrics
from claimlens.verifier.parse import parse_verdict

TEST_RUN, DEV_RUN = "final-test-w8a8", "sft-a-w8a8-cal"
DATASETS = ["healthver", "scifact", "healthver_tr", "scifact_tr"]
LABELS4 = [c.value for c in CLAIM_LABELS]


def load(run: str, ds: str, split: str, data_dir: Path, pred_dir: Path) -> list[dict] | None:
    path = pred_dir / run / f"{ds}_{split}.jsonl"
    if not path.exists():
        return None
    store = RawStore(path)
    rows = []
    for ex in load_examples(data_dir, ds, split):
        row = store.rows[ex.example_id]
        v = parse_verdict(row["raw"], len(ex.evidence))
        rows.append(
            {
                "claim": ex.claim,
                "gold": ex.label.value,
                "pred": (v.label or Label.NEI).value,
                "probs": row.get("label_probs"),
                "doc": ex.doc_id or ex.example_id,
            }
        )
    return rows


def f1(rows: list[dict]) -> float:
    return classification_metrics(
        [Label(r["gold"]) for r in rows], [Label(r["pred"]) for r in rows]
    )["macro_f1"]


def cluster_ci(rows: list[dict], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of macro-F1, resampling claims (each claim has several evidence pairs)."""
    by_claim: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_claim[r["claim"]].append(r)
    groups = list(by_claim.values())
    rng = random.Random(seed)
    stats = sorted(f1([r for _ in groups for r in rng.choice(groups)]) for _ in range(n_boot))
    return stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def routing(rows: list[dict], t: float, threshold: float) -> dict:
    conf = [apply_temperature(r["probs"], t)[r["pred"]] if r["probs"] else 0.0 for r in rows]
    raw = [r["probs"][r["pred"]] if r["probs"] else 0.0 for r in rows]
    correct = [r["pred"] == r["gold"] for r in rows]
    kept = [i for i, c in enumerate(conf) if c >= threshold]
    risky = [r["gold"] == "NEI" and r["pred"] == "SUPPORTS" for r in rows]
    return {
        "n": len(rows),
        "coverage": len(kept) / len(rows),
        "accuracy_all": sum(correct) / len(rows),
        "accuracy_kept": sum(correct[i] for i in kept) / max(len(kept), 1),
        "nei_to_supports_all": sum(risky),
        "nei_to_supports_kept": sum(risky[i] for i in kept),
        "ece_raw": ece(raw, correct)["ece"],
        "ece_temperature": ece(conf, correct)["ece"],
        "auroc": auroc(conf, correct),
    }


def claim_level(rows: list[dict]) -> tuple[list[str], dict[str, list[str]]]:
    claims: dict[str, dict] = defaultdict(lambda: {"gold": [], "v": []})
    for r in rows:
        claims[r["claim"]]["gold"].append(Label(r["gold"]))
        p = r["probs"][r["pred"]] if r["probs"] else 1.0
        claims[r["claim"]]["v"].append(DocVerdict(r["doc"], Label(r["pred"]), p))
    cs = [claims[k] for k in sorted(claims)]
    gold = [gold_claim_label(c["gold"]).value for c in cs]
    return gold, {
        "majority": [majority(c["v"]).value for c in cs],
        "tau=0": [aggregate(c["v"], 0.0).value for c in cs],
    }


def main(
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    reports_dir: Path = Path("reports"),
    calibration: Path = Path("resources/calibration/sft-a-w8a8.json"),
) -> None:
    cal = json.loads(calibration.read_text())
    t, thr = cal["temperature"], cal["thresholds"][f"{cal['default_coverage']:.2f}"]
    report: dict = {"calibration": {"temperature": t, "threshold": thr}}
    lines = [
        "# Final evaluation on the held-out test sets",
        "",
        "Run once, with every setting frozen on dev: Run A served as W8A8, temperature "
        f"{t:.2f} and review threshold {thr:.3f} (80% coverage on dev), aggregation tau = 0, "
        "top-3 retrieval. Nothing was changed after seeing these numbers.",
        "",
        "## Verifier (oracle evidence)",
        "",
        "| dataset | dev macro-F1 | test macro-F1 (95% CI over claims) | test accuracy "
        "| test pairs |",
        "|---|---|---|---|---|",
    ]
    test: dict[str, list[dict]] = {}
    for ds in DATASETS:
        rows = load(TEST_RUN, ds, "test", data_dir, pred_dir)
        if rows is None:
            lines.append(f"| {ds} | | not run | | |")
            continue
        test[ds] = rows
        dev = load(DEV_RUN, ds, "dev", data_dir, pred_dir)
        lo, hi = cluster_ci(rows)
        acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        dev_f1 = f"{f1(dev):.3f}" if dev else "–"
        lines.append(
            f"| {ds} | {dev_f1} | **{f1(rows):.3f}** [{lo:.3f}, {hi:.3f}] | {acc:.3f} "
            f"| {len(rows)} |"
        )
        report[ds] = {
            "test_macro_f1": f1(rows),
            "ci": [lo, hi],
            "test_accuracy": acc,
            "dev_macro_f1": f1(dev) if dev else None,
        }

    lines += [
        "",
        "## Routing with the dev threshold",
        "",
        "| claims | split | coverage | accuracy all → kept | NEI→SUPPORTS all → kept | "
        "ECE raw → temperature | AUROC |",
        "|---|---|---|---|---|---|---|",
    ]
    groups = {"English": ["healthver", "scifact"], "Turkish": ["healthver_tr", "scifact_tr"]}
    for name, dss in groups.items():
        for split, run in (("dev", DEV_RUN), ("test", TEST_RUN)):
            rows = []
            for ds in dss:
                rows += load(run, ds, split, data_dir, pred_dir) or []
            if not rows or not all(r["probs"] for r in rows[:50]):
                continue
            r = routing(rows, t, thr)
            report[f"routing_{name}_{split}"] = r
            lines.append(
                f"| {name} | {split} | {r['coverage']:.0%} | {r['accuracy_all']:.3f} → "
                f"{r['accuracy_kept']:.3f} | {r['nei_to_supports_all']} → "
                f"{r['nei_to_supports_kept']} | {r['ece_raw']:.3f} → {r['ece_temperature']:.3f} | "
                f"{r['auroc']:.3f} |"
            )

    if "healthver" in test:
        gold, systems = claim_level(test["healthver"])
        d = bootstrap_delta(gold, systems["majority"], systems["tau=0"], LABELS4)
        conf = per_class_f1(gold, systems["tau=0"], LABELS4)["CONFLICTING"]
        lines += [
            "",
            "## Claim-level verdicts, HealthVer test (oracle evidence)",
            "",
            f"{len(gold)} claims; gold: "
            + ", ".join(f"{g} {gold.count(g)}" for g in LABELS4)
            + ".",
            "",
            "| aggregation | 4-class macro-F1 | CONFLICTING P / R |",
            "|---|---|---|",
            f"| majority vote | {macro_f1(gold, systems['majority'], LABELS4):.3f} | – |",
            f"| any SUPPORTS / REFUTES abstract counts (tau = 0) | "
            f"{macro_f1(gold, systems['tau=0'], LABELS4):.3f} | "
            f"{conf['precision']:.2f} / {conf['recall']:.2f} |",
            "",
            f"Δ vs majority: {d['delta']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] "
            "(dev: +0.244).",
        ]
        report["claim_level_healthver_test"] = {"vs_majority": d, "conflicting": conf}

    od = reports_dir / "pipeline_test" / "open_domain.json"
    if od.exists():
        o = json.loads(od.read_text())
        lines += [
            "",
            f"## Full pipeline, SciFact test ({o['n_claims']} claims, all 5,183 abstracts)",
            "",
            "| evidence | evidence recall | claim macro-F1 | Δ vs oracle (95% CI) "
            "| abstract label F1 |",
            "|---|---|---|---|---|",
        ]
        for name, s in o["systems"].items():
            d = s["vs_oracle"]
            delta = (
                "–"
                if name == "oracle"
                else (f"{d['delta']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
            )
            lines.append(
                f"| {name} | {s['evidence_recall']:.2f} | {s['macro_f1']:.3f} | {delta} | "
                f"{s['abstract']['f1']:.3f} |"
            )
        lat = o.get("latency", {})
        if lat:
            lines += [
                "",
                "Latency, one claim at a time (P50 / P95 s): "
                + ", ".join(
                    f"{k} {v['p50']:.2f} / {v['p95']:.2f}"
                    for k, v in lat.items()
                    if k in ("retrieve", "verify", "total")
                )
                + ".",
            ]
        report["open_domain_test"] = o
    lines.append("")
    (reports_dir / "final_test.md").write_text("\n".join(lines))
    (reports_dir / "final_test.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
