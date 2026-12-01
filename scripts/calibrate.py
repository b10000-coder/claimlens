"""Calibration and selective prediction (route low-confidence verdicts to human review).

For each run: label confidence from token log-probs, ECE before/after temperature
scaling, and a risk-coverage table. The temperature is cross-fitted over claims (fit on
one half of the English dev claims, evaluate on the other, then swap), so the reported
calibration is never measured on the data it was fitted on. The English temperature is
also applied unchanged to Turkish claims, to see whether calibration transfers.

Usage:
    uv run python scripts/calibrate.py
    uv run python scripts/calibrate.py --runs sft-a-w8a8-cal --out reports/calibration_w8a8.md \
        --export resources/calibration/sft-a-w8a8.json

--export writes what serving needs for the served run: the temperature fit on all English dev
claims and the confidence threshold for each coverage (computed with that temperature).
"""

import json
from pathlib import Path

import typer

from claimlens.data.schema import Label
from claimlens.training.dpo_data import assign_fold
from claimlens.verifier.confidence import (
    apply_temperature,
    auroc,
    ece,
    fit_isotonic,
    fit_temperature,
    risk_coverage,
)
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.metrics import classification_metrics
from claimlens.verifier.parse import parse_verdict

RUNS = "sft-a-en-qwen35_4b-cal,dpo-a-qwen35_4b-cal"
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
    runs: str = RUNS,
    export: Path | None = None,
    default_coverage: float = 0.8,
) -> None:
    report, lines = {}, ["# Calibration and selective prediction (dev)", ""]
    run_list = [r.strip() for r in runs.split(",") if r.strip()]
    for run in run_list:
        en = load(run, EN, data_dir, pred_dir)
        has_tr = all((pred_dir / run / f"{ds}_dev.jsonl").exists() for ds in TR)
        tr = load(run, TR, data_dir, pred_dir) if has_tr else en  # placeholder, not reported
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

        # cross-fitted isotonic map on the raw confidence (monotone: same ranking)
        raw_conf = calibrated(en, 1.0)
        correct_en = [r["pred"] == r["gold"] for r in en]
        conf_iso = [0.0] * len(en)
        for k in (0, 1):
            fit_idx = [i for i, r in enumerate(en) if r["fold"] != k]
            f = fit_isotonic([raw_conf[i] for i in fit_idx], [correct_en[i] for i in fit_idx])
            for i, r in enumerate(en):
                if r["fold"] == k:
                    conf_iso[i] = f(raw_conf[i])
        iso_all = fit_isotonic(raw_conf, correct_en)
        raw_conf_tr = calibrated(tr, 1.0)
        iso_tr = [iso_all(c) for c in raw_conf_tr]
        correct_tr = [r["pred"] == r["gold"] for r in tr]

        raw_en = summary(en, calibrated(en, 1.0))
        cal_en = summary(en, conf_cal)
        raw_tr = summary(tr, calibrated(tr, 1.0))
        cal_tr = summary(tr, calibrated(tr, t_all))
        report[run] = {
            "turkish_evaluated": has_tr,
            "logprob_coverage": len(have) / len(en),
            "argmax_agrees_with_output": agree,
            "temperature_folds": temps,
            "temperature_all_en": t_all,
            "en_raw": raw_en,
            "en_calibrated": cal_en,
            "tr_raw": raw_tr,
            "tr_calibrated_with_en_T": cal_tr,
            "en_ece_isotonic": ece(conf_iso, correct_en)["ece"],
            "tr_ece_isotonic_en_fit": ece(iso_tr, correct_tr)["ece"],
            "en_auroc": auroc(raw_conf, correct_en),
            "tr_auroc": auroc(raw_conf_tr, correct_tr),
        }

        lines += [
            f"## {run}",
            "",
            f"Label log-probs recovered for {len(have) / len(en):.1%} of English examples; "
            f"their argmax matches the generated label in {agree:.1%}. "
            f"Temperature (fit on all English dev claims): {t_all:.2f}; cross-fitted folds: "
            f"{temps[0]:.2f} / {temps[1]:.2f}.",
            "",
            "| claims | ECE raw | ECE temperature | ECE isotonic | AUROC (error detection) |",
            "|---|---|---|---|---|",
            f"| English (cross-fitted calibrators) | {raw_en['ece']['ece']:.3f} | "
            f"{cal_en['ece']['ece']:.3f} | {report[run]['en_ece_isotonic']:.3f} | "
            f"{report[run]['en_auroc']:.3f} |",
            (
                f"| Turkish (English calibrators unchanged) | {raw_tr['ece']['ece']:.3f} | "
                f"{cal_tr['ece']['ece']:.3f} | {report[run]['tr_ece_isotonic_en_fit']:.3f} | "
                f"{report[run]['tr_auroc']:.3f} |"
                if has_tr
                else "| Turkish | not run | | | |"
            ),
            "",
            "AUROC: how well confidence separates correct from wrong verdicts (0.5 = no signal);",
            "it decides how useful the review route is. ECE: how far the stated confidence is",
            "from the observed accuracy.",
            "",
            "Selective prediction, English claims (calibrated confidence; the rest goes to "
            "human review):",
            "",
            "Macro-F1 at low coverage is misleading: the most confident verdicts are mostly NEI,",
            "so some classes nearly vanish from the kept set. Accuracy is the metric to read.",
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

    if export is not None:
        run = run_list[0]
        en = load(run, EN, data_dir, pred_dir)
        t = report[run]["temperature_all_en"]
        rc = summary(en, calibrated(en, t))["risk_coverage"]
        serving = {
            "run": run,
            "temperature": t,
            "default_coverage": default_coverage,
            "thresholds": {f"{r['coverage']:.2f}": r["threshold"] for r in rc},
            "accuracy_at_coverage": {f"{r['coverage']:.2f}": r["accuracy"] for r in rc},
            "note": "Thresholds are per (claim, abstract) verdict on English dev; the pipeline "
            "applies them to the claim confidence, which is the confidence of one such verdict.",
        }
        export.parent.mkdir(parents=True, exist_ok=True)
        export.write_text(json.dumps(serving, indent=2) + "\n")
        print(f"serving calibration written to {export}")

    out.write_text("\n".join(lines))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
