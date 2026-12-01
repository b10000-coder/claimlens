# Full pipeline on SciFact test: oracle vs retrieved evidence

300 claims (gold: SUPPORTS 124, REFUTES 64, NEI 112); corpus 5183 abstracts; retriever `hybrid_rerank`; verifier `claimlens-sft-a-w8a8`; aggregation tau = 0.

| evidence | evidence recall | claim macro-F1 (3 cl.) | Δ vs oracle (95% CI) | abstract label F1 (P / R) | CONFLICTING predicted |
|---|---|---|---|---|---|
| oracle | 1.00 | 0.827 | – | 0.841 (0.85 / 0.83) | 0 |
| retrieved top-1 | 0.80 | 0.802 | -0.025 [-0.057, +0.005] | 0.687 (0.73 / 0.65) | 0 |
| retrieved top-3 | 0.90 | 0.808 | -0.019 [-0.054, +0.014] | 0.636 (0.56 / 0.74) | 5 |
| retrieved top-5 | 0.94 | 0.796 | -0.032 [-0.064, -0.001] | 0.600 (0.49 / 0.77) | 5 |

## Latency budget: one claim, one user, top-3 (2x T4)

| stage | P50 s | P95 s |
|---|---|---|
| decompose | 0.000 | 0.000 |
| retrieve | 2.002 | 2.183 |
| verify | 1.469 | 2.166 |
| aggregate | 0.000 | 0.000 |
| route | 0.000 | 0.000 |
| total | 3.484 | 4.291 |

Routed to human review (CONFLICTING): 2 of 300 claims.
