# ClaimLens

[![ci](https://github.com/b10000-coder/claimlens/actions/workflows/ci.yml/badge.svg)](https://github.com/b10000-coder/claimlens/actions/workflows/ci.yml)

**Evidence-grounded verification of medical claims, with a fine-tuned small verifier that runs on a free GPU.**

Given a health claim, or a whole LLM answer, ClaimLens:

1. Splits the input into atomic claims.
2. Retrieves scientific abstracts.
3. Decides for each abstract whether it **supports** the claim, **refutes** it, or is **not enough** to say (NEI).
4. Combines these into one verdict per claim, using **conflicting** when the sources disagree.
5. Sends verdicts it is unsure about to a human.

![ClaimLens demo: single claims, a decomposed answer and a Turkish claim](assets/demo.gif)

Every verdict points to the exact evidence sentences behind it. Claims can be English or Turkish; the evidence stays English.

It is a verification component, not a chatbot. One claim's report from the demo (shortened):

```json
{
  "claim": "Statins may reduce the risk of heart attacks.",
  "label": "SUPPORTS",
  "confidence": 0.83,
  "route": "auto",
  "documents": [
    {
      "title": "The benefits of statins in people without established cardiovascular disease ...: meta-analysis of randomised controlled trials",
      "label": "SUPPORTS",
      "rationale": ["Treatment with statins significantly reduced the risk of all cause mortality (odds ratio 0.88, ...), major coronary events (0.70, ...) ..."]
    }
  ]
}
```

> **Status:** complete research prototype; the final numbers on the held-out test sets are below. See [ROADMAP.md](ROADMAP.md).

## What the demo shows

A live run on Kaggle (2× T4): the W8A8 verifier on one GPU, the decomposer and retrieval on the other, and a FastAPI service behind a Gradio UI. What the recording at the top shows:

- **A decomposed answer.** "Statins lower LDL cholesterol. They may also reduce the risk of heart attacks, and taking them at night is required for them to work." becomes three claims. The heart-attack claim is SUPPORTED by an RCT meta-analysis (0.83), and the hedge "may" survives decomposition. The planted false claim about taking statins at night gets NEI: no abstract supports it.
- **Turkish.** "D vitamini takviyesi yaşlılarda kırık riskini azaltır." retrieves the same English abstracts as its English version and gets the same verdict (0.72 vs 0.71).
- **A risky approval, shown on purpose.** "Vitamin D supplementation reduces the risk of fractures in older adults" is SUPPORTED at 0.71, just above the review threshold (0.64), on indirect evidence: a study that estimates optimal intake, and a correlation in postmenopausal women. Calibrated routing halves such approvals on dev and on test; it does not remove them. Likewise, "Statins lower LDL cholesterol" is supported by a gallstone abstract, because the 5,183-abstract corpus has no direct one.

## Architecture

```mermaid
flowchart LR
    IN["claim or LLM answer<br/>(EN / TR)"] --> D["decompose<br/>Qwen3.5-4B W8A8<br/>(sentence fallback)"]
    D --> R["retrieve top-3<br/>BM25 + bge-m3 → RRF<br/>→ bge-reranker"]
    R --> V["verify each abstract<br/>Qwen3.5-4B + LoRA, W8A8 on vLLM<br/>{rationale ids, label} + log-probs"]
    V --> A["aggregate per claim<br/>SUPPORTS / REFUTES /<br/>CONFLICTING / NEI"]
    A --> C["confidence<br/>(temperature-scaled)"]
    C --> RT{"route"}
    RT -->|"confident"| OUT["report<br/>(FastAPI /verify)"]
    RT -->|"low confidence<br/>or CONFLICTING"| Q["human review queue<br/>(SQLite)"]
```

Offline: SciFact + HealthVer → unified schema → EN→TR translation with checks and review → SFT (Run A; Run B with Turkish) → cross-fitted DPO pairs → DPO (evaluated, not used) → calibration → quantization. The graph is LangGraph; each stage is a plain function, timed per request.

## Why this is hard

- A model that says "supported" whenever the topic matches looks good on easy data and is dangerous in practice. The costly error is **NEI → SUPPORTS**: approving a claim the evidence does not back.
- Small models fail at the format before they fail at the task: unparseable output, rationales that don't exist, "thinking" modes that add 10 s per claim.
- Evaluation is easy to get wrong. HealthVer pairs each claim with ~8 evidence passages, so 1,917 dev examples are only 230 independent claims; naive confidence intervals are far too narrow.

## Final results (held-out test sets)

Run once at the end, with every setting frozen on dev: Run A served as W8A8, calibration temperature 4.48, review threshold 0.644, aggregation tau = 0, top-3 retrieval. Nothing was changed after seeing these numbers. Full report: [`reports/final_test.md`](reports/final_test.md).

| | dev | test (95% CI over claims) |
|---|---|---|
| Verifier macro-F1, HealthVer | 0.862 | **0.838** [0.799, 0.874] |
| Verifier macro-F1, SciFact | 0.802 | **0.840** [0.794, 0.881] |
| Verifier macro-F1, HealthVer with Turkish claims | – | 0.824 [0.786, 0.861] |
| Verifier macro-F1, SciFact with Turkish claims | – | 0.777 [0.722, 0.824] |
| `CONFLICTING` detection P / R, HealthVer claims | 0.78 / 0.78 | **0.84 / 0.83** |
| Full pipeline claim macro-F1, SciFact, top-3 retrieval (oracle evidence) | 0.777 (0.780) | **0.808** (0.827) |
| Latency per claim, P50 / P95 | – | 3.48 s / 4.29 s |

Routing with the threshold chosen on dev:

| claims | auto-answered | accuracy: all → auto-answered | NEI→SUPPORTS approvals: all → auto-answered | AUROC |
|---|---|---|---|---|
| English, dev | 80% | 0.874 → 0.922 | 65 → 37 | 0.746 |
| English, test | 78% | 0.843 → 0.880 | 72 → 37 | 0.643 |
| Turkish, test | 71% | 0.823 → 0.870 | 93 → 42 | 0.648 |

**What held up on test:**
- The dev threshold transfers: it auto-answers 78% of test claims, against an 80% target.
- Risky approvals are halved in both languages.
- Claim-level aggregation beats majority vote by +0.29 [+0.24, +0.33].
- Retrieval at top-3 costs no significant claim-level F1: −0.019 [−0.054, +0.014]. Top-5 does: −0.032 [−0.064, −0.001].

**What was weaker:**
- Confidence separates right from wrong verdicts less well on test than on dev (AUROC 0.64 vs 0.75).
- Temperature scaling barely improves calibration on test (ECE 0.122 → 0.118).
- The review route still helps, but by less than dev suggested.

**What did not transfer:** top-3 was best for abstract-level F1 on dev; on test top-1 is (0.687 vs 0.636).

**Other notes:**
- HealthVer test is 2.4 points below dev.
- SciFact dev (95 pairs) was too small to estimate SciFact well.
- Turkish claims are auto-answered less often (71% vs 78%), the safe direction.

## Development results (dev sets)

### 1. Retrieval: SciFact, evidence-level relevance

| method | nDCG@10 |
|---|---|
| BM25 | 0.838 |
| dense (bge-m3) | 0.818 |
| hybrid (RRF) | 0.867 |
| **hybrid + reranker (bge-reranker-v2-m3)** | **0.899** (recall@1 0.800) |

The metric code was validated against the BEIR reference first (BM25 nDCG@10 0.686 vs 0.665 reported on the BEIR query set).

### 2. Verifier: zero-shot vs fine-tuned (Qwen3.5-4B, 16-bit LoRA)

| model | HealthVer macro-F1 | HealthVer REFUTES F1 | SciFact macro-F1 | p50 latency (T4, before the serving work of section 6) |
|---|---|---|---|---|
| Phi-4-mini, zero-shot | 0.511 | 0.263 | 0.574 | – |
| Qwen3.5-4B, zero-shot | 0.621 | 0.567 | 0.606 | 10.0 s |
| **Qwen3.5-4B, SFT (Run A, English)** | **0.863** | **0.829** | **0.791** | **5.6 s** |

Parse success is 100% after SFT. Latency halved because the model was trained to output only rationale ids and a label: the selected evidence sentences *are* the explanation, so no free text is generated.

### 3. Turkish: is Turkish training data worth it?

Claims were machine-translated into Turkish; evidence stays English. Three ways to handle a Turkish claim:

| HealthVer dev (230 claims) | macro-F1 |
|---|---|
| Run A, English claims (reference) | 0.863 |
| Run A, Turkish claims directly (English-only training) | 0.835 |
| Run B, Turkish claims (training data + 25% Turkish) | 0.818 |
| **Run A, translate-test** (Turkish claim → English → Run A) | **0.855** |

Paired bootstrap over claims ([`reports/verifier/run_b_significance.md`](reports/verifier/run_b_significance.md)):

- English-only fine-tuning transfers to Turkish with a small but real gap (−2.9, 95% CI [−5.6, −0.4]).
- Adding Turkish training data gave **no significant change** in either language (Turkish −1.7, CI [−4.4, +0.9]; English −1.6, CI [−4.0, +0.4]).
- Translate-test beats Run B on Turkish (+3.7, CI [+0.5, +7.4]), at the cost of one extra model call per claim.

A negative result, measured carefully: for this model, translating the claim is a better use of effort than translating training data.

### 4. DPO: fewer risky approvals, but only slightly

DPO on top of Run A, trained on held-out mistakes of the same recipe (2,139 pairs from cross-fitting; NEI → SUPPORTS is the largest group). The preference was learned and generalised (reward accuracy 0.48 → 0.86 on training pairs, 0.81 on held-out claims), but it moved few decisions:

| HealthVer dev | Run A | DPO |
|---|---|---|
| macro-F1 | 0.863 | 0.858 (−0.5, CI [−1.4, +0.2]) |
| NEI → SUPPORTS, English claims | 60 | 55 |
| NEI → SUPPORTS, Turkish claims | 69 | 60 |
| REFUTES recall | 0.849 | 0.818 |

The model became more cautious, as intended, and paid for it with REFUTES cases drifting to NEI. A likely reason the effect is small: Run A had seen every training claim, so the pairs were not its *own* mistakes. The final model is chosen after calibration, where a confidence threshold controls the same trade-off explicitly.

### 5. Calibration and human review: the confidence is the safety mechanism

Confidence comes from the token log-probs of the label (top-20 alternatives at its first token), conditioned on the evidence the model selected. Calibrators are cross-fitted over claims, so they are never evaluated on what they were fitted on.

| | Run A | DPO |
|---|---|---|
| ECE, raw | 0.096 | 0.125 |
| ECE, temperature scaling | 0.082 (T = 4.6) | 0.016 (T = 8.3) |
| ECE, isotonic | 0.038 | **0.016** |
| AUROC, error detection | 0.750 | 0.736 (difference not significant) |

Routing the least confident verdicts to a human (English dev, Run A):

| auto-decided | sent to review | accuracy | NEI → SUPPORTS |
|---|---|---|---|
| 100% | 0% | 0.876 | 65 |
| 90% | 10% | 0.903 | 47 |
| **80%** | **20%** | **0.923** | **34** |
| 70% | 30% | 0.929 | 20 |

- **Calibration is not what decides a review queue.** DPO is better calibrated (isotonic ECE 0.016 vs 0.038), but calibration can be repaired afterwards with a monotone map. In separating right from wrong verdicts the two models are statistically indistinguishable (AUROC −0.013, 95% CI [−0.060, +0.029]; paired bootstrap over claims). At the operating point Run A is better: accuracy at 80% coverage 0.923 vs 0.908 (−1.1 points, CI [−2.5, −0.1], p = 0.03), and 34 vs 40 risky approvals kept ([`reports/calibration_significance.md`](reports/calibration_significance.md)).
- **Final model: Run A**, operating at 80% coverage: one claim in five goes to a human, accuracy on the rest rises to 92.3% and risky approvals roughly halve. A single threshold, adjustable per deployment; DPO's whole training run moved the same error count from 60 to 55.
- **Served with temperature scaling, re-fitted on the W8A8 model** (T = 4.48, [`reports/calibration_w8a8.md`](reports/calibration_w8a8.md)): one number to export and apply. Isotonic is better calibrated (W8A8 dev ECE 0.041 vs 0.076). The routing threshold is unaffected; the confidence shown to users is conservative in the middle range (0.65 shown at 0.82 observed accuracy). Wiring isotonic into serving is listed under future work.
- The English calibrator transfers to Turkish claims (ECE 0.109 → 0.009, AUROC 0.767), but the Turkish dev claims are translations of the English ones, so this is not an independent test.
- Low-confidence verdicts are disproportionately SUPPORTS/REFUTES (empty-rationale NEI verdicts are the most confident), so the review queue is enriched in claims that need a decision.

Full report: [`reports/calibration.md`](reports/calibration.md).

### 6. Serving: fp16 vs quantized on one T4

Run A served with vLLM 0.34 on a single Tesla T4 (16 GB, `--dtype half`, up to 64 concurrent sequences). Quantization is data-free round-to-nearest with llm-compressor (compressed-tensors format): all 347 linear layers of the language model are quantized; `lm_head`, the vision tower and the MTP head stay fp16. Latency: 256 HealthVer dev requests, greedy decoding, JSON-schema output, after a 16-request warm-up.

| variant | weights | KV cache | HealthVer F1 (Δ vs fp16, 95% CI) | P95 @ 1 user | P95 @ 64 users | req/s @ 64 users |
|---|---|---|---|---|---|---|
| fp16 | 8.6 GiB | 30K tokens | 0.863 | 1.68 s | 13.6 s | 5.5 |
| **W8A8 (INT8)** | 5.3 GiB | 98K tokens | 0.858 (−0.006 [−0.011, −0.001]) | 0.69 s | **11.4 s** | **7.6** |
| W4A16 | 3.7 GiB | 122K tokens | 0.842 (−0.021 [−0.033, −0.010]) | **0.52 s** | 14.8 s | 6.0 |

- **One user:** decoding is memory-bound, so the fewest weight bytes win. W4A16 has 3.2× lower P95 than fp16.
- **Under load** the bottleneck moves to compute. W8A8 runs its matrix multiplies on INT8 tensor cores; W4A16 dequantizes to fp16 first, so its advantage fades and it ends with the worst tail (P99 18.3 s at 64 users). W8A8 gives +37% throughput over fp16.
- **Quality:** both drops are significant, but W8A8's is half a point. SciFact dev (95 examples) is too small to tell (0.791 / 0.816 / 0.810).
- **Choice: W8A8** for serving: near-lossless, the best throughput and tail latency under load, and 3.2× more KV cache than fp16. Full table by concurrency: [`reports/serving.md`](reports/serving.md).

### 7. Full pipeline: decompose → retrieve → verify per abstract → aggregate → route

**Claim-level verdicts.** A claim is checked against several pieces of evidence. HealthVer annotates ~8 evidence passages per claim, and 60 of the 230 dev claims have both supporting and refuting passages: a natural gold label for `CONFLICTING`. With oracle evidence ([`reports/aggregation.md`](reports/aggregation.md)):

| aggregation | 4-class macro-F1 | CONFLICTING P / R |
|---|---|---|
| majority vote (cannot say CONFLICTING) | 0.538 | – |
| **any SUPPORTS / REFUTES passage counts** | **0.782** | 0.78 / 0.78 |
| passages below a confidence threshold ignored (threshold cross-fitted) | 0.772 | 0.79 / 0.75 |

+0.24 macro-F1 over majority vote ([+0.20, +0.29]). A confidence threshold adds nothing (the verifier's SUPPORTS / REFUTES are already confident), so confidence is used only for routing.

**Open domain** (SciFact dev, 81 claims, retrieval over all 5,183 abstracts, verifier W8A8; [`reports/pipeline/open_domain.md`](reports/pipeline/open_domain.md); the 300 test claims are in the final results above):

| evidence | evidence recall | claim macro-F1 | Δ vs oracle (95% CI) | abstract label F1 |
|---|---|---|---|---|
| oracle (annotated abstracts) | 1.00 | 0.780 | – | 0.776 |
| retrieved top-1 | 0.76 | 0.787 | +0.008 [−0.045, +0.061] | 0.635 |
| **retrieved top-3 (default)** | 0.92 | 0.777 | −0.003 [−0.049, +0.039] | **0.686** |
| retrieved top-5 | 0.96 | 0.765 | −0.015 [−0.067, +0.033] | 0.655 |

- Retrieval costs no measurable claim-level F1 at this sample size. More abstracts raise recall but add wrong SUPPORTS / REFUTES on irrelevant ones, so abstract-level F1 peaks at top-3.
- **vLLM is not bit-reproducible across runs** (batch composition changes the numerics): an identical second run flipped 4 of 81 claim verdicts, and oracle macro-F1 moved from 0.817 to 0.780. Differences below ~0.04 on 81 claims are noise.

**Latency** (one user, one claim, top-3, 2× T4): verification 1.26 s (P95 1.90 s). Retrieving a new claim takes about 2 s (1.90–2.06 s on four live demo requests: BM25, dense encoding and reranking 20 abstracts). The evaluation run reported 0.03 s, but only because the reranker's score cache already held those claim–abstract pairs from the accuracy table; the script now clears the cache before timing. End to end: **about 3.3 s per claim**, split roughly 60/40 between retrieval and the LLM; the final test run measured 3.48 s P50 (4.29 s P95) with the cache cleared. Decomposing a three-claim paragraph adds 1.3–2.2 s. Embedding the corpus takes 7 minutes once.

**Decomposition** (base Qwen3.5-4B, W8A8; 60 synthetic paragraphs, each three SciFact dev claims in a row):

- 163/180 claims recovered. 15 of the 17 misses are five paragraphs for which the model returned **no claims at all**: a silent failure. The pipeline now falls back to one claim per sentence and marks the report (`decomposition: "fallback"`); the numbers here are from before that fix.
- Hedges: none changed. Negations: two flagged, both the same claim; once "not" became "rather than" (meaning kept), once the contrast "not subcutaneous fat" was dropped (information lost).
- 159/163 recovered claims got the same verdict as the original claim on its own.
- This is an easy test: the input sentences are already atomic claims. Real LLM answers will be harder.

## Engineering decisions worth reading

| decision | why |
|---|---|
| Claim-level paired bootstrap for every comparison | Examples sharing a claim are not independent; resampling claims gives honest CIs (±2–4 points on HealthVer dev, ±6–9 on SciFact dev). |
| DPO pairs by cross-fitting | The SFT model has memorised its training set and makes almost no mistakes there. Two models trained on claim-disjoint halves label the half they never saw: 18.7% genuine errors. |
| DPO loss written in-house (≈30 lines, tested) | Tokenisation, chat template and prompt masking are exactly those of SFT and inference; no dependency on a fast-moving trainer API. A regression test caught `transformers.Trainer` skipping gradient-accumulation scaling for models whose `forward` takes `**kwargs` (a silent 16× larger update). |
| Translator from a different model family (TranslateGemma 12B vs Qwen verifier) | The verifier is not evaluated on its own phrasing. |
| Translation QA in three layers | Automatic checks (hedges, numbers, length) flagged 26.6%; a modality-preserving second pass cut that to 9.1% (the translator systematically softened facts: "increases" → "may increase"); every Turkish dev/test claim was then reviewed. 133 corrections, including negation flips ("antibiotics **do** work" → "do **not** work") that would have reversed gold labels. |
| JSON-schema-guided decoding, rationale before label | 100% parseable output; the label is conditioned on the evidence the model chose. |
| Verifier reads the full abstract | Best sentence-level rationale selection reached F1 ≈ 0.5: too weak to filter evidence before the verifier. |
| W8A8 (INT8) for serving, not 4-bit | On a T4, 4-bit weight-only wins only for a single user; under load INT8 tensor cores win (+37% vs +9% throughput over fp16) and cost half a point of F1 instead of two. |
| Claim verdict: any SUPPORTS / REFUTES source counts; both → `CONFLICTING` | Beats majority vote by 0.24 macro-F1 on HealthVer dev; a confidence threshold did not help, so it was dropped. |
| `CONFLICTING` always goes to human review | Choosing between contradicting sources is a judgement call, not a model output. |
| Decomposition never drops input | The model silently returned nothing for 5 of 60 paragraphs; the pipeline falls back to sentences and says so in the report. |
| vLLM pinned; the UI in its own environment | `uv add fastapi` wrote a lower bound vLLM 0.34 cannot meet, and uv silently installed an older vLLM that could not load the Qwen3.5 tokenizer. Pinning turned the silent downgrade into a resolver error. |
| Test sets touched once, at the end | Every choice (model, quantization, threshold, tau, top-k) was made on dev; the final run reports what held and what did not, without retuning. |
| Latency measured with caches cleared | A warm reranker cache made retrieval look free (0.03 s instead of ~2 s) and the LLM look like 98% of the time; the demo exposed it. |
| Free compute only | Development on a MacBook M1 (16 GB); GPU jobs as background Kaggle notebooks on 2× T4 ([`notebooks/kaggle/`](notebooks/kaggle/)), both GPUs used in parallel. |

## API and demo

```bash
curl -s localhost:8080/verify -H 'content-type: application/json' \
  -d '{"text": "Statins lower LDL cholesterol. They may also reduce the risk of heart attacks.", "mode": "answer"}'
```

The response holds one report per atomic claim:

- `label`: `SUPPORTS`, `REFUTES`, `CONFLICTING` or `NEI`.
- `confidence`: temperature-scaled on the served model (`resources/calibration/sft-a-w8a8.json`).
- `route`: `auto` or `human_review`. A claim goes to human review if its confidence is below the 80%-coverage threshold, or if its label is `CONFLICTING`.
- The cited evidence sentences of each retrieved abstract.

Each response also includes per-stage timings. `GET /reviews` lists the human-review queue (SQLite) and `POST /reviews/{id}` resolves an item.

- **Run it:** [`notebooks/kaggle/09_demo.ipynb`](notebooks/kaggle/09_demo.ipynb). It starts both vLLM servers, the API and the Gradio UI with a public link. Its input is the models built by notebook 08.
- [`docker/compose.yaml`](docker/compose.yaml) describes the same stack on one GPU machine. It is **untested**, because Kaggle has no Docker.

## Limitations

- **HealthVer splits share topics** (claim-disjoint, but every dev topic appears in train), so HealthVer scores are optimistic. SciFact results point the same way but its dev set is small (95 examples).
- **Single seed** per training run.
- **No input guardrails yet** beyond a length limit: no PII masking or prompt-injection filtering.
- **Decomposition was tested only on synthetic paragraphs** (concatenated claims).
- **Confidence discriminates less well on test than on dev** (AUROC 0.64 vs 0.75), so the review route catches fewer errors than the dev numbers promise.
- **Small corpus.** 5,183 SciFact abstracts: absence of evidence gives NEI, not REFUTES, and indirect evidence can be read as support (see the demo).
- **Turkish claims are machine translations.** Real user Turkish is noisier; the cross-lingual numbers are likely optimistic.
- **Turkish translations were reviewed by an LLM (Claude, a third model family), not by a human annotator.** The Turkish train subset was only partly reviewed (~15% residual noise estimated from a random sample).

## Future work

- Isotonic calibration in serving; a larger, natural Turkish test set; human review of the Turkish train subset.
- A larger corpus (SciFact-Open, 500K abstracts) and a sufficiency check before answering SUPPORTS.
- Input guardrails (PII masking, prompt-injection filtering); a streamed progress response.
- Decomposition evaluated on real LLM answers; the QLoRA (Phi-4-mini) and cross-dataset ablations from the roadmap.

## Intended use and risks

Research and engineering demonstration. **Not a medical device** and not intended for diagnosis or treatment decisions. Details: [model card](docs/MODEL_CARD.md), [data card](docs/DATA_CARD.md).

| risk | mitigation in ClaimLens | what remains |
|---|---|---|
| Approving a claim the evidence does not back (NEI → SUPPORTS) | Calibrated routing (20% to review on dev) halves these; `CONFLICTING` always goes to review | 37 of 72 remain on English test; indirect evidence can look supportive |
| Evidence missing from the corpus | NEI when nothing relevant is found | NEI is not REFUTES: a false claim with no direct counter-evidence is not flagged as false |
| Turkish input | Same pipeline, cross-lingual; Turkish claims go to review more often | Evaluated on machine translations; real user Turkish is noisier |
| Decomposition changes the input | Sentence fallback instead of dropping text; hedges and negations checked in evaluation | One contrast clause was dropped in the synthetic test |
| Over-trust in the confidence number | Shown confidence is conservative in the middle range | It ranks errors less well on test than on dev |
| Prompt injection, personal data | Length limit only | Not addressed |

## Reproduce

```bash
uv sync --all-groups
./scripts/download_data.sh
uv run python scripts/prepare_data.py
uv run python scripts/eval_retrieval.py            # retrieval table
uv run python scripts/translate_claims.py --build-only   # Turkish splits from tracked translations
uv run python scripts/significance.py --suite run_b
uv run pytest
```

GPU work runs on Kaggle (2× T4). Import a notebook from [`notebooks/kaggle/`](notebooks/kaggle/), enable GPU, internet and an `HF_TOKEN` secret, add the inputs listed below, then *Save & Run All*; each notebook ends by packing its predictions and reports into a `.tar.gz`, and the local scripts build the tables from those.

| notebook | does | input |
|---|---|---|
| `01_run_a_sft_en` | Run A: English SFT, dev evaluation | – |
| `02_run_b_sft_entr_and_xling` | Run B (+25% Turkish), cross-lingual evaluation | – |
| `03_dpo_crossfit_pairs` | two claim-disjoint SFT models, held-out mistakes → DPO pairs | – |
| `04_dpo_train_eval` | DPO on Run A, evaluation | Run A adapter |
| `05_calibration_logprobs` | Run A and DPO with label log-probs | both adapters |
| `06_serving_quantization` | fp16 / W8A8 / W4A16 quality and latency | Run A adapter |
| `07_pipeline_open_domain` | full pipeline on SciFact dev, decomposition test | Run A adapter |
| `08_models_and_calibration` | builds the served W8A8 models (kept as output), re-fits calibration | Run A adapter |
| `09_demo` | API + Gradio demo with a public link (run interactively) | output of 08 |
| `10_final_test` | one-time evaluation on the test sets | output of 08 |

Local reports: `scripts/significance.py`, `calibrate.py`, `serving_report.py`, `eval_aggregation.py`, `final_test.py`.
