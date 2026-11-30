"""Latency / throughput of a running vLLM server on real verifier requests.

Sends the same HealthVer dev prompts at several concurrency levels (after a warm-up)
and records per-request latency (P50/P95/P99) and requests per second. Run it while the
server is up, e.g. through serve_and_eval.sh's AFTER_EVAL hook.

Usage:
    python scripts/bench_serving.py --run fp16 --model claimlens-sft-a-fp16
"""

import asyncio
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Annotated

import typer

from claimlens.verifier.client import LLMClient
from claimlens.verifier.evaluate import load_examples
from claimlens.verifier.prompt import build_messages


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, max(0, round(q * (len(values) - 1))))]


def summarize(latencies: list[float], wall_s: float) -> dict:
    return {
        "requests": len(latencies),
        "p50_s": percentile(latencies, 0.50),
        "p95_s": percentile(latencies, 0.95),
        "p99_s": percentile(latencies, 0.99),
        "mean_s": statistics.mean(latencies),
        "requests_per_s": len(latencies) / wall_s,
        "wall_s": wall_s,
    }


def memory_from_log(text: str) -> dict:
    out = {}
    m = re.search(r"Model loading took ([\d.]+) GiB", text)
    if m:
        out["weights_gib"] = float(m.group(1))
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
    if m:
        out["kv_cache_tokens"] = int(m.group(1).replace(",", ""))
    return out


def main(
    run: Annotated[str, typer.Option(help="Name for the report (e.g. fp16).")],
    model: Annotated[str, typer.Option(help="Served model name.")],
    base_url: str = "http://localhost:8000/v1",
    n: int = 256,
    concurrencies: str = "1,8,32,64",
    warmup: int = 16,
    data_dir: Path = Path("data/processed"),
    out_dir: Path = Path("reports/serving"),
) -> None:
    examples = load_examples(data_dir, "healthver", "dev", limit=n, seed=0)
    batch = [build_messages(ex.claim, ex.evidence, "sft") for ex in examples]
    results = {}
    for c in [int(x) for x in concurrencies.split(",")]:
        client = LLMClient(
            base_url=base_url,
            model=model,
            temperature=0.0,
            max_tokens=128,
            response_format="json_schema",
            prompt_variant="sft",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            concurrency=c,
            timeout_s=600,
        )
        asyncio.run(client.complete_many(batch[:warmup], lambda *a: None))
        latencies: list[float] = []
        t0 = time.perf_counter()
        asyncio.run(
            client.complete_many(batch, lambda i, text, lat, acc=latencies: acc.append(lat))
        )
        results[c] = summarize(latencies, time.perf_counter() - t0)
        r = results[c]
        print(
            f"{run} c={c:>3}: p50 {r['p50_s']:.2f}s  p95 {r['p95_s']:.2f}s  "
            f"{r['requests_per_s']:.2f} req/s"
        )
    log = os.environ.get("VLLM_LOG")
    report = {
        "run": run,
        "model": model,
        "n": n,
        "by_concurrency": results,
        "memory": memory_from_log(Path(log).read_text()) if log and Path(log).exists() else {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    typer.run(main)
