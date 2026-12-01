# ClaimLens — Roadmap

Evidence-grounded verification of medical claims and LLM answers, with a fine-tuned bilingual (EN/TR) verifier, calibrated abstention and self-hosted inference.

Legend: 🖥️ local (CPU is fine) · ⚡ needs GPU (Kaggle, 2× T4)

---

## Phase 0 — Project setup 🖥️
- [x] Repo, `uv init`, Python 3.12
- [x] Tooling: ruff, pytest, pydantic, pre-commit
- [x] Package layout (see *Repository structure*)
- [x] GitHub Actions: lint + unit tests
- [x] `.env.example`

**Done when:** `uv run pytest` and `uv run ruff check` pass in CI.

## Phase 1 — Data 🖥️
- [x] Loaders: SciFact (claims + corpus), HealthVer (official splits)
- [x] Unified schema (pydantic): `Claim`, `Document`, `Evidence`, `Label ∈ {SUPPORTS, REFUTES, NEI}`
- [x] Label mapping (SciFact SUPPORT/CONTRADICT, HealthVer Supports/Refutes/Neutral → unified)
- [x] Splits: SciFact test labels are not public → use SciFact dev as test, carve dev from train
- [x] Dataset stats report (label distribution, lengths) → `reports/data_stats.md`
- [x] Unit tests for loaders and mapping

**Done when:** one command produces cached, validated JSONL for every split.

## Phase 2 — Retrieval 🖥️ (⚡ optional for embedding the large corpus)
- [x] `configs/` with one YAML per experiment (first: retrieval)
- [x] BM25 baseline (`bm25s`)
- [x] Dense: `bge-m3` (multilingual → supports TR queries later)
- [x] Hybrid: Reciprocal Rank Fusion
- [x] Reranker: `bge-reranker-v2-m3`
- [x] Hierarchical step: abstract → sentence (rationale selection)
- [x] Eval on SciFact: Recall@k, Precision@k, nDCG@10, MRR (doc level); rationale sentence P/R/F1
- [x] Results table: BM25 / dense / hybrid / hybrid+rerank
- [ ] (Later) scale corpus to SciFact-Open (500K abstracts)

**Done when:** retrieval table is in `reports/` and reproducible from one command.

## Phase 3 — Zero-shot verifier baseline 🖥️/⚡
- [x] Prompt + strict JSON output schema (label, rationale sentence ids, explanation)
- [x] Robust output parsing + failure counting
- [x] Compare 2–3 open base models zero-shot (e.g. Qwen / Llama / Gemma ~8B) on EN dev
- [x] Pick the base model by measurement, document why
- [x] Metrics: macro-F1, per-class F1, confusion matrix, parse-failure rate
- [ ] Note published baselines for comparison (BioNLP 2026 small-LLM QLoRA study)

**Done when:** "Base" row of the main results table exists.

## Phase 4 — Turkish data 🖥️
- [x] Translate claims with an open LLM (TranslateGemma 12B, different family from the verifier): all dev + test claims + 25% of train claims
- [x] QA: automatic consistency checks (hedges, numbers, length) + modality-preserving second pass; LLM review of every TR dev/test claim and of flagged/random train claims (`reports/translation_review*.md`)
- [x] TR dev/test sets: TR claim → EN evidence (translations tracked in `resources/translations/`)
- [x] Translate-test baseline: TR claim → EN → EN model (HealthVer TR dev 0.855 vs 0.835 direct; +6.9 s/claim on M1, `reports/translate_test.md`)

**Done when:** TR test set is frozen and the translate-test row exists.

## Phase 5 — SFT (LoRA) ⚡
- [x] SFT data builder: claim + evidence → JSON (rationale ids + label; explanation dropped, the selected evidence sentences are the explanation)
- [x] Train with Unsloth + PEFT, 16-bit LoRA (Qwen3.5), fixed seeds, configs in YAML
- [ ] Ablation: QLoRA on Phi-4-mini
- [x] Run A: EN-only SFT (dev macro-F1: HealthVer 0.621 → 0.863, SciFact 0.606 → 0.791)
- [x] Run B: EN + 25% TR SFT: no significant effect on TR or EN; translate-test beats it on HealthVer TR (+3.7, p=0.03), see `reports/verifier/run_b_significance.md`
- [x] Eval both on EN and TR dev (paired cluster bootstrap); EN does not regress significantly. Test sets stay untouched until the final model
- [ ] OOD: train SciFact → test HealthVer and vice versa

**Done when:** ablation table rows A and B exist, adapters saved.

## Phase 6 — DPO ⚡
- [x] Preference pairs by cross-fitting: chosen = gold answer, rejected = a held-out model's wrong answer (2,139 pairs, `reports/dpo_pairs.md`)
- [x] Train DPO on top of Run A (own loss + RPO anchor, fresh LoRA, beta 0.1, 2 epochs; held-out pair reward accuracy 0.81)
- [x] Eval: macro-F1 unchanged (HealthVer -0.5, CI [-1.4, +0.2]); NEI->SUPPORTS 60->55 (EN), 69->60 (TR); REFUTES recall -3.1. Final model chosen after calibration (Phase 8)

**Done when:** "SFT+DPO" row exists; final model chosen.

## Phase 7 — Multi-agent pipeline 🖥️
- [x] Claim decomposition (answer → atomic claims); sentence fallback when the model returns nothing; synthetic eval
- [x] LangGraph graph: decompose → retrieve → verify per document → aggregate (incl. conflict) → route (rationales come from the verifier itself)
- [x] Conflict detection: SUPPORTS and REFUTES among the sources → `CONFLICTING` (HealthVer dev P / R 0.78)
- [x] Consensus across per-document verdicts; N-sample self-consistency dropped (N× cost under greedy decoding)
- [x] Human-review queue (SQLite) for low-confidence and `CONFLICTING` outputs
- [x] End-to-end (open-domain) eval on SciFact dev: retrieval at top-3 costs no measurable claim-level F1

**Done when:** one call returns a per-claim structured report.

## Phase 8 — Calibration & human review 🖥️/⚡
- [x] Label confidence from token log-probs (top-20 at the first label token)
- [x] ECE + reliability table; temperature scaling vs isotonic, cross-fitted over claims
- [x] Selective prediction: risk-coverage table, AUROC for error detection (Run A 0.750, DPO 0.736)
- [x] Operating point: 80% coverage, accuracy 0.876 -> 0.923, NEI->SUPPORTS 65 -> 34 (20% to human review)
- [x] Final model: Run A (`reports/calibration.md`); served with temperature scaling re-fitted on the W8A8 model (`reports/calibration_w8a8.md`)
- [x] Wire the threshold into the API response (`route: auto | human_review`), done in Phase 10

**Done when:** calibration report exists and the routing threshold is chosen.

## Phase 9 — Serving & latency ⚡
- [x] Merge LoRA, serve with vLLM (OpenAI-compatible server)
- [x] Quantize (data-free W8A8 and W4A16; AWQ dropped: no Marlin kernels on T4); compare with fp16: quality (bootstrap), P50/P95/P99, throughput → W8A8 chosen
- [x] Load test script with fixed concurrency levels (1/8/32/64, `scripts/bench_serving.py`)
- [x] Latency budget per stage: about 3.3 s per claim, retrieval ~2 s and verification ~1.3 s (the first measurement of 0.03 s for retrieval was a reranker-cache artefact)

**Done when:** latency table exists with hardware noted.

## Phase 10 — API & demo 🖥️
- [x] FastAPI `POST /verify` (claim or full answer) with calibrated review routing; SSE progress stream not done
- [ ] Reuse input guardrails (PII masking, injection blocking) from the retail project (not done: only a length limit)
- [x] Minimal Gradio demo (EN default, TR example), public link from Kaggle
- [x] Docker compose: API + vLLM (written, untested: no Docker on Kaggle)

**Done when:** demo GIF recorded. ✅ (`assets/demo.gif`)

## Phase 11 — Documentation
- [x] README: problem, demo, architecture (Mermaid), dev and final test results, design decisions
- [x] Intended use / not a medical device; short risk table
- [x] Model card + data card (`docs/MODEL_CARD.md`, `docs/DATA_CARD.md`)
- [x] Limitations and future work

---

## Main results tables (targets)

1. **Verification:** Base · EN-only SFT · Translate-test · EN+TR SFT · EN+TR SFT+DPO — EN F1, TR F1, rationale F1
2. **Retrieval:** BM25 · dense · hybrid · hybrid+rerank — R@k, P@k, nDCG@10
3. **Serving:** fp16 · W8A8 · W4A16 — quality, P50/P95, throughput
4. **Calibration:** ECE before/after, accuracy at fixed coverage

## Key decisions (log)

| Decision | Why |
|---|---|
| Claim verification over drug-label QA / trial matching | Public labeled benchmarks (HealthVer, SciFact) → credible metrics; contradiction + abstention are native to the task |
| HealthVer as main verification set | 14K pairs, official splits, hard NEI (inconclusive evidence) |
| SciFact for retrieval + rationale eval | Gold evidence sentences; SciFact-Open for large-corpus retrieval |
| General multilingual base model, not a Turkish-specific one | Turkish-specific models mostly don't beat general ones at similar size (CETVEL, EACL 2026) |
| Mixed EN+TR SFT, with EN-only and translate-test as baselines | Translate-train beats zero-shot transfer; a small multilingual share is enough |
| Open-weight model for translation and data generation | Avoids ToS limits on training with proprietary model outputs |
| LangGraph | Breadth beyond Google ADK (used in the retail project); explicitly named in target roles |
| Single-turn API, not a chatbot | The product is the verification report; easier to evaluate |
| Keep official HealthVer splits | Claim-disjoint (1/230 test claims in train) but topic-overlapping (100% of test topics in train); kept for comparability with published results, true generalization measured by cross-dataset eval |
| Hybrid (BM25 + bge-m3, RRF) + cross-encoder rerank as retrieval default | Each component beats the previous on every metric (SciFact test nDCG@10 0.838 → 0.867 → 0.899, recall@1 0.712 → 0.800) |
| Verifier sees the full abstract; sentence scorers only for highlighting and as baseline | Abstracts are short (~10 sentences); best top-3 selection still loses all evidence in 9% of cases |
| Base model candidate: Qwen3.5-4B (pending QLoRA check on T4); fallback Phi-4-mini | Zero-shot HealthVer dev macro-F1 0.621 vs 0.511, REFUTES F1 0.567 vs 0.263; Gemma 4 E4B does not start on T4 (Triton kernel needs 96 KB shared memory, T4 has 64 KB) |
| Model selection on dev splits only | Test splits reserved for final reporting; SciFact dev (95) differences under ~2 points treated as noise (run-to-run variance) |
| Base model: Qwen3.5-4B, 16-bit LoRA (fp32 compute on T4) | Best zero-shot model; smoke test on T4: loss 0.74 → 0.03, no NaN, 10.5 GB peak, ~2.2 h per epoch on full data. Unsloth advises against QLoRA for Qwen3.5 and switches it to fp32 because fp16 is unstable |
| Phi-4-mini kept as QLoRA ablation | Trains on T4 in 3.7 GB, ~1.4 h per epoch; lets the report compare 16-bit LoRA vs QLoRA |
| Translator: TranslateGemma 12B (Ollama) | Fewest meaning errors in a 3-model comparison; different model family from the verifier (Gemma vs Qwen), so the verifier is not tested on its own phrasing |
| Modality-preserving second translation pass | 12B systematically softened factual claims ("increases" → "artırabilir"), which can invalidate gold labels; an explicit instruction fixed 82 of 181 flagged claims |
| All TR dev/test claims reviewed (LLM: Claude, a third model family) | Unflagged translations still had ~18% meaning errors (random sample), incl. negation flips; TR scores must reflect the model, not translation noise. TR train keeps ~15% noise (documented) |
| TR train subset = 25% of train claims | Keeps Run A vs Run B a one-variable comparison at modest translation cost |
| SFT target without free-text explanation | The selected evidence sentences are a faithful explanation; generated text adds latency and can be unfaithful |
| Significance: paired bootstrap over claims | HealthVer has ~8 evidence pairs per claim, so examples are not independent; resampling claims gives honest CIs (±2-4 points on HealthVer dev, ±6-9 on SciFact dev) |
| Base model for DPO and the pipeline: Run A (EN-only SFT) | Run B (+25% TR) gave no significant gain in either language; Run A is simpler and transfers to TR with a small gap (-2.9 on HealthVer). TR input: direct (fast) or translate-test (+2.0, extra call) |
| Final model chosen after calibration, not after DPO | DPO moved the model in the intended direction but only slightly (fewer NEI->SUPPORTS, at a cost in REFUTES recall). A calibrated confidence threshold controls the same risk trade-off explicitly; pick Run A vs DPO on the risk-coverage curve |
| Choose the model at the operating point, not by calibration (ECE) | ECE can be repaired afterwards with a monotone calibrator. AUROC: no significant difference (DPO -0.013, CI [-0.060, +0.029]); accuracy at 80% coverage: Run A better (+1.1, p = 0.03). DPO is better calibrated (isotonic ECE 0.016 vs 0.038); Run A is simpler (no DPO stage) |
| Isotonic over temperature scaling (analysis); temperature in serving | Run A's reliability curve is mis-shaped (over- and under-confident in different ranges); one temperature cannot fix that, a monotone map can. Serving uses the temperature re-fitted on the W8A8 model (one exported number): the routing threshold is unaffected and the displayed confidence errs on the conservative side; isotonic in serving is future work |
| Operating point: 80% coverage | Halves NEI->SUPPORTS at a 20% review rate; a single threshold that a deployment can move |

## Repository structure

```
.
├── src/claimlens/
│   ├── data/          # loaders, schema, translation, Turkish splits
│   ├── retrieval/     # bm25, dense, hybrid, rerank, rationale selection
│   ├── verifier/      # prompts, parsing, vLLM client, metrics, confidence, significance
│   ├── training/      # SFT and DPO data, DPO loss and trainer
│   ├── pipeline/      # LangGraph graph, decomposition, aggregation, review queue
│   └── api/           # FastAPI app and pipeline builder
├── configs/           # one YAML per experiment / service
├── scripts/           # CLI entry points (training, evaluation, reports, serving)
├── reports/           # generated tables (dev and final test)
├── resources/         # translation caches, DPO pairs, serving calibration
├── annotations/       # translation review sheets (prefilled_by=llm)
├── notebooks/kaggle/  # GPU notebooks 01-10
├── demo/              # Gradio UI
├── docker/            # compose file (untested)
├── docs/              # model card, data card
├── assets/            # demo GIF
└── tests/
```

## Final evaluation
- [x] One-time evaluation on the held-out test sets with all settings frozen on dev (`reports/final_test.md`)
