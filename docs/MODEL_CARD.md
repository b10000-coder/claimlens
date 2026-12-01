# Model card: ClaimLens verifier (Run A, served as W8A8)

## Summary

A claim–evidence verifier. Given a health claim and one scientific abstract (or evidence passage), it returns which evidence sentences matter and a label:

```json
{"rationale": [2, 5], "label": "REFUTES"}
```

Labels: `SUPPORTS`, `REFUTES`, `NEI` (not enough information). It is one component of the ClaimLens pipeline, which adds retrieval, claim-level aggregation (with `CONFLICTING`) and routing to human review.

| | |
|---|---|
| Base model | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0, see the base model's LICENSE), thinking mode off |
| Fine-tuning | 16-bit LoRA (r 16, alpha 16, all attention and MLP projections), 1 epoch, effective batch 16, lr 2e-4, seed 42 (`configs/training/sft_a_en_qwen35_4b.yaml`) |
| Training data | HealthVer train + SciFact train, English claims only (see the [data card](DATA_CARD.md)) |
| Output | JSON constrained by a schema at decoding time; rationale ids come before the label, so the label is conditioned on the chosen evidence |
| Served as | LoRA merged, then W8A8 (INT8 weights and activations), data-free round-to-nearest with llm-compressor; vLLM 0.34, one T4 |
| Confidence | probability of the generated label from the top-20 token log-probs, temperature-scaled (T = 4.48, fitted on English dev with the served model) |
| Routing | confidence below 0.644 (80% coverage on dev) or claim label `CONFLICTING` → human review |

Other models in the pipeline, used without fine-tuning: Qwen3.5-4B (W8A8) for claim decomposition, BAAI/bge-m3 for dense retrieval, BAAI/bge-reranker-v2-m3 for reranking.

## Evaluation (held-out test sets, evaluated once)

| | macro-F1 (95% CI over claims) |
|---|---|
| HealthVer test | 0.838 [0.799, 0.874] |
| SciFact test | 0.840 [0.794, 0.881] |
| HealthVer test, Turkish claims | 0.824 [0.786, 0.861] |
| SciFact test, Turkish claims | 0.777 [0.722, 0.824] |

With the dev threshold, the model auto-answers 78% of English test pairs. Accuracy rises from 0.843 (all pairs) to 0.880 (auto-answered pairs), and NEI→SUPPORTS approvals fall from 72 to 37. Error-detection AUROC is 0.643 on test, against 0.746 on dev. Full report: [`reports/final_test.md`](../reports/final_test.md). Development results, ablations and significance tests are in the README.

## Intended use

Research and engineering demonstration of evidence-grounded claim verification with calibrated abstention. **Not a medical device.** Not for diagnosis, treatment or any decision about a person's health.

## Limitations

- **Trained on English claims only.** Turkish works through cross-lingual transfer: 1.4 to 6.3 points lower on test.
- **Evidence is English scientific text.** The verifier does not judge source quality, study design or recency; indirect evidence (a correlation, an intake estimate) can be read as support.
- **HealthVer train and test share topics,** so HealthVer scores are optimistic.
- **Single training seed.**
- **vLLM inference is not bit-reproducible across runs:** about 5% of claim verdicts flipped between two identical runs on SciFact dev.
- **The confidence is not a probability of being right.** It ranks errors moderately well (AUROC 0.64 on test), and the threshold was set on dev.
