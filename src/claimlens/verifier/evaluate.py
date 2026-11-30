"""Run a verifier over a dataset, cache raw outputs, and score them.

Raw model outputs are stored per example; parsing and scoring happen afterwards,
so the parser can be improved without re-querying the model.
"""

import asyncio
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from claimlens.data.io import read_jsonl
from claimlens.data.schema import Label, VerificationExample
from claimlens.retrieval.rationale import rationale_metrics
from claimlens.verifier.client import LLMClient
from claimlens.verifier.confidence import label_distribution
from claimlens.verifier.metrics import classification_metrics
from claimlens.verifier.parse import parse_verdict
from claimlens.verifier.prompt import build_messages


def load_examples(
    data_dir: Path, name: str, split: str, limit: int | None = None, seed: int = 0
) -> list[VerificationExample]:
    examples = read_jsonl(data_dir / name / f"{split}.jsonl", VerificationExample)
    if limit is not None and limit < len(examples):
        rng = random.Random(seed)
        keep = set(rng.sample(range(len(examples)), limit))
        examples = [ex for i, ex in enumerate(examples) if i in keep]
    return examples


class RawStore:
    """Append-only JSONL of raw outputs keyed by example_id (resumable)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["example_id"]] = row

    def add(self, example_id: str, raw: str, latency_s: float, **extra) -> None:
        row = {"example_id": example_id, "raw": raw, "latency_s": latency_s, **extra}
        self.rows[example_id] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def generate(client: LLMClient, examples: list[VerificationExample], store: RawStore) -> int:
    todo = [ex for ex in examples if ex.example_id not in store.rows]
    done = 0
    label_probs: dict[int, dict[str, float] | None] = {}

    def on_logprobs(i: int, tokens: list) -> None:
        label_probs[i] = label_distribution(tokens)

    def on_result(i: int, text: str, latency: float) -> None:
        nonlocal done
        extra = (
            {"label_probs": label_probs.pop(i, None)} if getattr(client, "top_logprobs", 0) else {}
        )
        store.add(todo[i].example_id, text, latency, **extra)
        done += 1
        print(f"\r  generated {done}/{len(todo)}", end="" if done < len(todo) else "\n", flush=True)

    if todo:
        variant = getattr(client, "prompt_variant", "zeroshot")
        batch = [build_messages(ex.claim, ex.evidence, variant) for ex in todo]
        if getattr(client, "top_logprobs", 0):
            asyncio.run(client.complete_many(batch, on_result, on_logprobs))
        else:
            asyncio.run(client.complete_many(batch, on_result))
    return len(todo)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return values[idx]


def score(examples: list[VerificationExample], store: RawStore) -> dict:
    gold, pred, statuses, latencies = [], [], Counter(), []
    rat_sel, rat_gold = [], []
    for ex in examples:
        row = store.rows[ex.example_id]
        verdict = parse_verdict(row["raw"], len(ex.evidence))
        statuses[verdict.status] += 1
        latencies.append(row["latency_s"])
        gold.append(ex.label)
        pred.append(verdict.label or Label.NEI)  # unparseable -> NEI (conservative)
        if ex.rationale_ids:  # gold rationale known and non-empty (SciFact SUPPORTS/REFUTES)
            rat_sel.append(verdict.rationale_ids)
            rat_gold.append(ex.rationale_ids)

    n = len(examples)
    out = classification_metrics(gold, pred)
    out |= {f"status_{s}": statuses[s] / n for s in ("ok", "recovered", "failed")}
    out |= {
        "latency_mean_s": statistics.mean(latencies) if latencies else 0.0,
        "latency_p50_s": _percentile(latencies, 0.5),
        "latency_p95_s": _percentile(latencies, 0.95),
    }
    if rat_gold:
        out["rationale"] = rationale_metrics(rat_sel, rat_gold)
    return out
