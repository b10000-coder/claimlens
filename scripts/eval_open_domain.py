"""Open-domain evaluation of the full pipeline on SciFact dev.

1. Oracle vs retrieval: the verifier sees either the annotated abstracts (oracle) or the top-k
   abstracts retrieved from the full 5,183-abstract corpus. Claim-level 3-class macro-F1
   (a CONFLICTING prediction counts as an error) and SciFact abstract-level label F1.
2. Latency budget: the pipeline run claim by claim (one user), timings per stage.
3. Decomposition: paragraphs built from 3 dev claims each are run through the pipeline with
   decomposition on. Measured: how many claims come back (token-F1 matching), hedges or
   negations lost, and whether the verdict matches the verdict for the original claim.
   The paragraphs are concatenated claims, so this is an easy, synthetic test.
"""

import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import typer
import yaml

from claimlens.data.io import read_jsonl
from claimlens.data.schema import Document, Label
from claimlens.data.translate import _EN_EPISTEMIC, _NEGATION
from claimlens.pipeline.aggregate import (
    DocVerdict,
    aggregate,
    bootstrap_delta,
    gold_claim_label,
    macro_f1,
    per_class_f1,
)
from claimlens.pipeline.decompose import Decomposer, match_claims
from claimlens.pipeline.graph import Pipeline, PipelineConfig
from claimlens.pipeline.review_queue import ReviewQueue
from claimlens.pipeline.verify import DocumentVerifier
from claimlens.retrieval.registry import build_retriever
from claimlens.retrieval.rerank import ScoreCache
from claimlens.verifier.client import LLMClient
from claimlens.verifier.evaluate import load_examples

LABELS3 = [Label.SUPPORTS.value, Label.REFUTES.value, Label.NEI.value]


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


def load_claims(data_dir: Path, split: str = "dev") -> list[dict]:
    claims: dict[str, dict] = defaultdict(lambda: {"docs": {}})
    for ex in load_examples(data_dir, "scifact", split):
        c = claims[ex.claim_id]
        c["claim"] = ex.claim
        c["docs"][ex.doc_id] = ex.label
    return [
        {
            "claim_id": cid,
            "claim": c["claim"],
            "docs": c["docs"],
            "gold": gold_claim_label(list(c["docs"].values())).value,
        }
        for cid, c in sorted(claims.items())
    ]


def abstract_f1(claims: list[dict], predicted: list[dict[str, Label]]) -> dict:
    """SciFact abstract-level label-only: a (doc, label) pair is correct if the doc is gold
    evidence with that label. Gold = annotated SUPPORTS/REFUTES docs; NEI predictions ignored."""
    tp = fp = fn = 0
    for c, pred in zip(claims, predicted, strict=True):
        gold = {(d, lab) for d, lab in c["docs"].items() if lab != Label.NEI}
        got = {(d, lab) for d, lab in pred.items() if lab != Label.NEI}
        tp += len(gold & got)
        fp += len(got - gold)
        fn += len(gold - got)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def main(
    config: Annotated[Path, typer.Option()] = Path("configs/pipeline/open_domain.yaml"),
    data_dir: Path = Path("data/processed"),
    out_dir: Path = Path("reports/pipeline"),
    skip_decomposition: bool = False,
    split: str = "dev",
) -> None:
    cfg = yaml.safe_load(config.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = {d.doc_id: d for d in read_jsonl(data_dir / "scifact" / "corpus.jsonl", Document)}
    claims = load_claims(data_dir, split)
    gold = [c["gold"] for c in claims]
    print(f"{len(claims)} claims, gold: " + ", ".join(f"{g} {gold.count(g)}" for g in set(gold)))

    rcfg = yaml.safe_load(Path(cfg["retrieval"]["config"]).read_text())
    retriever = build_retriever(
        cfg["retrieval"]["name"], rcfg["retrievers"][cfg["retrieval"]["name"]]
    )
    t0 = time.perf_counter()
    retriever.index(list(corpus.values()))
    index_s = time.perf_counter() - t0
    print(f"indexed {len(corpus)} abstracts in {index_s:.0f}s")

    verifier = DocumentVerifier(LLMClient(**cfg["verifier"]), cfg["calibration_temperature"])

    # ---- 1. oracle vs retrieved evidence --------------------------------------------------
    oracle_pairs = [(c["claim"], corpus[d]) for c in claims for d in c["docs"] if d in corpus]
    oracle_res = verifier(oracle_pairs)
    by_claim: dict[str, dict[str, Label]] = defaultdict(dict)
    oracle_v: dict[str, list[DocVerdict]] = defaultdict(list)
    for (claim, doc), r in zip(oracle_pairs, oracle_res, strict=True):
        by_claim[claim][doc.doc_id] = r.label
        oracle_v[claim].append(DocVerdict(doc.doc_id, r.label, r.confidence))
    systems = {"oracle": [aggregate(oracle_v[c["claim"]]).value for c in claims]}
    abstract = {"oracle": abstract_f1(claims, [by_claim[c["claim"]] for c in claims])}

    kmax = max(cfg["ks"])
    rankings = retriever.search([c["claim"] for c in claims], kmax)
    retrieved = [[d for d, _ in r] for r in rankings]
    pairs = [(c["claim"], corpus[d]) for c, ids in zip(claims, retrieved, strict=True) for d in ids]
    flat = verifier(pairs)
    res = [flat[i * kmax : (i + 1) * kmax] for i in range(len(claims))]
    recall = {}
    for k in cfg["ks"]:
        verdicts = [
            [DocVerdict(d, r.label, r.confidence) for d, r in zip(ids[:k], rr[:k], strict=True)]
            for ids, rr in zip(retrieved, res, strict=True)
        ]
        systems[f"retrieved top-{k}"] = [aggregate(v).value for v in verdicts]
        abstract[f"retrieved top-{k}"] = abstract_f1(
            claims, [{v.doc_id: v.label for v in vs} for vs in verdicts]
        )
        ev = [{d for d, lab in c["docs"].items() if lab != Label.NEI} for c in claims]
        hit = [len(e & set(ids[:k])) / len(e) for e, ids in zip(ev, retrieved, strict=True) if e]
        recall[k] = sum(hit) / len(hit)

    lines = [
        f"# Full pipeline on SciFact {split}: oracle vs retrieved evidence",
        "",
        f"{len(claims)} claims (gold: "
        + ", ".join(f"{g} {gold.count(g)}" for g in LABELS3 + ["CONFLICTING"] if g in gold)
        + f"); corpus {len(corpus)} abstracts; retriever `{cfg['retrieval']['name']}`; "
        f"verifier `{cfg['verifier']['model']}`; aggregation tau = 0.",
        "",
        "| evidence | evidence recall | claim macro-F1 (3 cl.) | Δ vs oracle (95% CI) | "
        "abstract label F1 (P / R) | CONFLICTING predicted |",
        "|---|---|---|---|---|---|",
    ]
    report: dict = {"split": split, "n_claims": len(claims), "index_s": index_s, "systems": {}}
    for name, pred in systems.items():
        mf = macro_f1(gold, pred, LABELS3)
        k = int(name.split("-")[1]) if name != "oracle" else None
        d = bootstrap_delta(gold, systems["oracle"], pred, LABELS3)
        a = abstract[name]
        delta = "–" if k is None else f"{d['delta']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
        rec = "1.00" if k is None else f"{recall[k]:.2f}"
        lines.append(
            f"| {name} | {rec} | {mf:.3f} | {delta} | {a['f1']:.3f} ({a['precision']:.2f} / "
            f"{a['recall']:.2f}) | {pred.count('CONFLICTING')} |"
        )
        report["systems"][name] = {
            "macro_f1": mf,
            "per_class": per_class_f1(gold, pred, LABELS3),
            "vs_oracle": d,
            "abstract": a,
            "evidence_recall": recall.get(k, 1.0),
        }

    # ---- 2. latency budget (one user, claim by claim) -------------------------------------
    # The accuracy run above already scored these claim-abstract pairs; a warm reranker cache
    # would make retrieval look free (it measured 0.03 s this way; uncached it is ~2 s).
    scorer = getattr(retriever, "scorer", None)
    if scorer is not None and hasattr(scorer, "cache"):
        scorer.cache = ScoreCache(None)
    pcfg = PipelineConfig(**cfg["pipeline"])
    queue_path = Path("outputs/pipeline/review_queue.sqlite")
    queue_path.unlink(missing_ok=True)
    queue = ReviewQueue(queue_path)
    decomposer = None if skip_decomposition else Decomposer(**cfg["decomposer"])
    pipe = Pipeline(retriever, corpus, verifier, decomposer, queue, pcfg)
    stage_times: dict[str, list[float]] = defaultdict(list)
    single = {}
    with (out_dir / "claim_reports.jsonl").open("w") as f:
        for c in claims:
            r = pipe.run(c["claim"])
            single[c["claim"]] = r.claims[0].label.value
            f.write(r.model_dump_json() + "\n")
            for s, t in r.timings_s.items():
                stage_times[s].append(t)
            stage_times["total"].append(sum(r.timings_s.values()))
    lines += [
        "",
        f"## Latency budget: one claim, one user, top-{pcfg.top_k} (2x T4)",
        "",
        "| stage | P50 s | P95 s |",
        "|---|---|---|",
    ]
    for s, ts in stage_times.items():
        lines.append(f"| {s} | {pct(ts, 0.5):.3f} | {pct(ts, 0.95):.3f} |")
    report["latency"] = {
        s: {"p50": pct(t, 0.5), "p95": pct(t, 0.95)} for s, t in stage_times.items()
    }
    routed = len(queue.pending())
    lines.append(f"\nRouted to human review (CONFLICTING): {routed} of {len(claims)} claims.")
    (out_dir / "open_domain.md").write_text("\n".join(lines) + "\n")
    (out_dir / "open_domain.json").write_text(json.dumps(report, indent=2) + "\n")

    # ---- 3. decomposition ------------------------------------------------------------------
    if decomposer is not None:
        try:
            lines += decomposition(cfg, claims, pipe, single, out_dir, report)
        except Exception as e:  # a failed decomposer must not lose the results above
            lines.append(f"\nDecomposition failed: {type(e).__name__}: {e}")
    lines.append("")
    (out_dir / "open_domain.md").write_text("\n".join(lines))
    (out_dir / "open_domain.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n".join(lines))


def decomposition(cfg, claims, pipe, single, out_dir: Path, report: dict) -> list[str]:
    lines: list[str] = []
    dc = cfg["decomposition"]
    rng = random.Random(dc["seed"])
    texts = [c["claim"] for c in claims]
    n_gold = n_found = n_pred = n_same = n_hedge = n_neg = n_fallback = 0
    times: list[float] = []
    examples = []
    with (out_dir / "decomposition.jsonl").open("w") as f:
        for _ in range(dc["n_paragraphs"]):
            group = rng.sample(texts, dc["claims_per_paragraph"])
            paragraph = " ".join(g if g.rstrip().endswith(".") else g + "." for g in group)
            r = pipe.run(paragraph, decompose=True)
            times.append(r.timings_s.get("decompose", 0.0))
            n_fallback += r.decomposition == "fallback"
            pred = [x.claim for x in r.claims]
            matches = match_claims(group, pred, dc["match_threshold"])
            n_gold += len(group)
            n_pred += len(pred)
            n_found += len(matches)
            for i, j in matches:
                g, p = group[i], pred[j]
                n_same += r.claims[j].label.value == single[g]
                n_hedge += len(_EN_EPISTEMIC.findall(g)) != len(_EN_EPISTEMIC.findall(p))
                n_neg += bool(_NEGATION.search(g)) != bool(_NEGATION.search(p))
            f.write(json.dumps({"paragraph": paragraph, "gold": group, "pred": pred}) + "\n")
            if len(examples) < 3:
                examples.append((paragraph, pred))
    lines += [
        "",
        f"## Decomposition: {dc['n_paragraphs']} synthetic paragraphs of "
        f"{dc['claims_per_paragraph']} claims (`{cfg['decomposer']['model']}`)",
        "",
        "| claims recovered | extra claims | sentence fallback | hedge changed | "
        "negation changed | same verdict as the original claim | decompose P50 / P95 s |",
        "|---|---|---|---|---|---|---|",
        f"| {n_found}/{n_gold} ({n_found / n_gold:.0%}) | {n_pred - n_found} | {n_fallback} | "
        f"{n_hedge} | {n_neg} | {n_same}/{n_found} ({n_same / max(n_found, 1):.0%}) | "
        f"{pct(times, 0.5):.2f} / {pct(times, 0.95):.2f} |",
        "",
        "Examples:",
        "",
    ]
    for para, pred in examples:
        lines += [f"- **in:** {para}", *[f"  - {p}" for p in pred]]
    report["decomposition"] = {
        "gold": n_gold,
        "recovered": n_found,
        "predicted": n_pred,
        "fallback_paragraphs": n_fallback,
        "same_verdict": n_same,
        "hedge_changed": n_hedge,
        "negation_changed": n_neg,
        "p50_s": pct(times, 0.5),
        "p95_s": pct(times, 0.95),
        "mean_s": statistics.mean(times),
    }
    return lines


if __name__ == "__main__":
    typer.run(main)
