"""Serving study report: fp16 vs W8A8 vs W4A16 for the final verifier (Run A).

Combines accuracy (dev macro-F1, paired bootstrap against fp16), latency/throughput by
concurrency and memory into reports/serving.md.
"""

import json
from pathlib import Path

import typer

from claimlens.data.schema import Label
from claimlens.verifier.evaluate import RawStore, load_examples
from claimlens.verifier.parse import parse_verdict
from claimlens.verifier.significance import paired_bootstrap

VARIANTS = ["fp16", "w8a8", "w4a16"]


def labels(run: str, ds: str, data_dir: Path, pred_dir: Path) -> dict:
    store = RawStore(pred_dir / run / f"{ds}_dev.jsonl")
    out = {}
    for ex in load_examples(data_dir, ds, "dev"):
        v = parse_verdict(store.rows[ex.example_id]["raw"], len(ex.evidence))
        out[ex.example_id] = (ex.claim, ex.label, v.label or Label.NEI)
    return out


def main(
    data_dir: Path = Path("data/processed"),
    pred_dir: Path = Path("outputs/predictions"),
    reports_dir: Path = Path("reports"),
) -> None:
    present = [v for v in VARIANTS if (reports_dir / "serving" / f"{v}.json").exists()]
    lines = ["# Serving study: Run A on one T4 (vLLM, fp16 vs quantized)", ""]
    lines += [
        "| variant | HealthVer F1 | Δ vs fp16 (95% CI) | SciFact F1 | weights GiB "
        "| KV cache tokens |",
        "|---|---|---|---|---|---|",
    ]
    base = {
        ds: labels("serve-sft-a-fp16", ds, data_dir, pred_dir) for ds in ("healthver", "scifact")
    }
    for v in present:
        acc = json.loads((reports_dir / "verifier" / f"serve-sft-a-{v}.json").read_text())
        bench = json.loads((reports_dir / "serving" / f"{v}.json").read_text())
        mem = bench.get("memory", {})
        delta = "–"
        if v != "fp16":
            cur = labels(f"serve-sft-a-{v}", "healthver", data_dir, pred_dir)
            ids = sorted(base["healthver"])
            r = paired_bootstrap(
                [base["healthver"][i][1] for i in ids],
                [base["healthver"][i][2] for i in ids],
                [cur[i][2] for i in ids],
                [base["healthver"][i][0] for i in ids],
            )
            delta = f"{r['delta']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
        lines.append(
            f"| {v} | {acc['healthver/dev']['macro_f1']:.3f} | {delta} | "
            f"{acc['scifact/dev']['macro_f1']:.3f} | {mem.get('weights_gib', '–')} | "
            f"{mem.get('kv_cache_tokens', '–')} |"
        )
    lines += ["", "Latency on 256 HealthVer dev requests (prompt ≈ 500 tokens, answer ≈ 30):", ""]
    lines += [
        "| variant | concurrency | P50 s | P95 s | P99 s | req/s |",
        "|---|---|---|---|---|---|",
    ]
    for v in present:
        bench = json.loads((reports_dir / "serving" / f"{v}.json").read_text())
        for c, r in bench["by_concurrency"].items():
            lines.append(
                f"| {v} | {c} | {r['p50_s']:.2f} | {r['p95_s']:.2f} | {r['p99_s']:.2f} | "
                f"{r['requests_per_s']:.2f} |"
            )
    lines.append("")
    (reports_dir / "serving.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    typer.run(main)
