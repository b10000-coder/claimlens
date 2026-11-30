"""Calibration and selective prediction (route low-confidence verdicts to human review).

For each run: label confidence from token log-probs, ECE before/after temperature
scaling, and a risk-coverage table. The temperature is cross-fitted over claims (fit on
one half of the English dev claims, evaluate on the other, then swap), so the reported
calibration is never measured on the data it was fitted on. The English temperature is
also applied unchanged to Turkish claims, to see whether calibration transfers.

Usage:
    uv run python scripts/calibrate.py
"""

import json
from pathlib import Path

import typer

from claimlens.data.schema import Label
from claimlens.training.dpo_data import assign_fold
from claimlens.verifier.confidence import apply_temperature, ece, fit_temperature, risk_coverage
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.metrics import classification_metrics
from claimlens.verifier.parse import parse_verdict

RUNS = ["sft-a-en-qwen35_4b-cal", "dpo-a-qwen35_4b-cal"]
EN, TR = ["healthver", "scifact"], ["healthver_tr", "scifact_tr"]
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def load(run: str, datasets: list[str], data_dir: Path, pred_dir: Path) -> list[dict]:
    rows = []
    for ds in datasets:
        store = RawStore(pred_dir / run / f"{ds}_dev.jsonl")
        en_claims = {
            ex.example_id: ex.claim for ex in load_examples(data_dir, ds.split("_")[0], "dev")
        }
        for ex in load_examples(data_dir, ds, "dev"):
            row = store.rows[ex.example_id]
            v = parse_verdict(row["raw"], len(ex.evidence))
            rows.append(
                {
                    "dataset": ds,
                    "gold": ex.label.value,
                    "pred": (v.label or Label.NEI).value,
                    "probs": row.get("label_probs"),
                    "fold": assign_fold(en_claims[ex.example_id.removesuffix("-tr")], 2),
                }
            )
    return rows


def calibrated(rows: list[dict], t: float) -> list[float]:
    """Confidence of the predicted label; missing log-probs -> 0 (sent to review first)."""
    return [apply_temperature(r["probs"], t)[r["pred"]] if r["probs"] else 0.0 for r in rows]


def summary(rows: list[dict], conf: list[float]) -> dict:
    correct = [r["pred"] == r["gold"] for r in rows]
    table = []
    for rc in risk_coverage(conf, correct, COVERAGES):
        kept = [rows[i] for i in rc.pop("kept_ids")]
        f1 = classification_metrics(
            [Label(r["gold"]) for r in kept], [Label(r["pred"]) for r in kept]
        )["macro_f1"]
        rc["macro_f1"] = f1
        rc["nei_to_supports"] = sum(r["gold"] == "NEI" and r["pred"] == "SUPPORTS" for r in kept)
        table.append(rc)
    return {"ece": ece(conf, correct), "risk_coverage": table}


def main(
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    out: Path = Path("reports/calibration.md"),
) -> None:
    report, lines = {}, ["# Calibration and selective prediction (dev)", ""]
    for run in RUNS:
        en, tr = load(run, EN, data_dir, pred_dir), load(run, TR, data_dir, pred_dir)
        have = [r for r in en if r["probs"]]
        agree = sum(max(r["probs"], key=r["probs"].get) == r["pred"] for r in have) / len(have)

        # cross-fitted temperature on English claims
        temps = {}
        conf_cal = [0.0] * len(en)
        for k in (0, 1):
            fit = [r for r in en if r["fold"] != k and r["probs"]]
            temps[k] = fit_temperature([r["probs"] for r in fit], [r["gold"] for r in fit])
            idx = [i for i, r in enumerate(en) if r["fold"] == k]
            for i, c in zip(idx, calibrated([en[i] for i in idx], temps[k]), strict=True):
                conf_cal[i] = c
        t_all = fit_temperature([r["probs"] for r in have], [r["gold"] for r in have])

        raw_en = summary(en, calibrated(en, 1.0))
        cal_en = summary(en, conf_cal)
        raw_tr = summary(tr, calibrated(tr, 1.0))
        cal_tr = summary(tr, calibrated(tr, t_all))
        report[run] = {
            "logprob_coverage": len(have) / len(en),
            "argmax_agrees_with_output": agree,
            "temperature_folds": temps,
            "temperature_all_en": t_all,
            "en_raw": raw_en,
            "en_calibrated": cal_en,
            "tr_raw": raw_tr,
            "tr_calibrated_with_en_T": cal_tr,
        }

        lines += [
            f"## {run}",
            "",
            f"Label log-probs recovered for {len(have) / len(en):.1%} of English examples; "
            f"their argmax matches the generated label in {agree:.1%}. "
            f"Temperature (fit on all English dev claims): {t_all:.2f}; cross-fitted folds: "
            f"{temps[0]:.2f} / {temps[1]:.2f}.",
            "",
            "| claims | ECE raw | ECE calibrated |",
            "|---|---|---|",
            f"| English (HealthVer + SciFact, cross-fitted T) | {raw_en['ece']['ece']:.3f} | "
            f"{cal_en['ece']['ece']:.3f} |",
            f"| Turkish (English T applied unchanged) | {raw_tr['ece']['ece']:.3f} | "
            f"{cal_tr['ece']['ece']:.3f} |",
            "",
            "Selective prediction, English claims (calibrated confidence; the rest goes to "
            "human review):",
            "",
            "| coverage | threshold | accuracy | macro-F1 | NEI→SUPPORTS kept |",
            "|---|---|---|---|---|",
        ]
        for rc in cal_en["risk_coverage"]:
            lines.append(
                f"| {rc['coverage']:.0%} | {rc['threshold']:.3f} | {rc['accuracy']:.3f} | "
                f"{rc['macro_f1']:.3f} | {rc['nei_to_supports']} |"
            )
        lines += [
            "",
            "Reliability (English, calibrated):",
            "",
            "| bin | n | confidence | accuracy |",
            "|---|---|---|---|",
        ]
        for b in cal_en["ece"]["bins"]:
            lines.append(
                f"| {b['lo']:.1f}-{b['hi']:.1f} | {b['n']} | "
                f"{b['confidence']:.3f} | {b['accuracy']:.3f} |"
            )
        lines.append("")

    out.write_text("\n".join(lines))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
