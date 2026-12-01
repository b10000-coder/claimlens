# Full pipeline on SciFact dev: oracle vs retrieved evidence

81 claims (gold: SUPPORTS 23, REFUTES 18, NEI 40); corpus 5183 abstracts; retriever `hybrid_rerank`; verifier `claimlens-sft-a-w8a8`; aggregation tau = 0.

| evidence | evidence recall | claim macro-F1 (3 cl.) | Δ vs oracle (95% CI) | abstract label F1 (P / R) | CONFLICTING predicted |
|---|---|---|---|---|---|
| oracle | 1.00 | 0.780 | – | 0.776 (0.78 / 0.78) | 0 |
| retrieved top-1 | 0.76 | 0.787 | +0.008 [-0.045, +0.061] | 0.635 (0.75 / 0.55) | 0 |
| retrieved top-3 | 0.92 | 0.777 | -0.003 [-0.049, +0.039] | 0.686 (0.66 / 0.71) | 2 |
| retrieved top-5 | 0.96 | 0.765 | -0.015 [-0.067, +0.033] | 0.655 (0.58 / 0.76) | 3 |

## Latency budget: one claim, one user, top-3 (2x T4)

| stage | P50 s | P95 s |
|---|---|---|
| decompose | 0.000 | 0.000 |
| retrieve | 0.026 | 0.033 |
| verify | 1.255 | 1.901 |
| aggregate | 0.000 | 0.000 |
| route | 0.000 | 0.000 |
| total | 1.285 | 1.927 |

> **Correction:** the retrieval times above came from a warm reranker score cache (the same claims had just been retrieved for the accuracy table). Uncached retrieval takes about 2 s per claim (live demo); `scripts/eval_open_domain.py` now clears the cache before timing.

Routed to human review (CONFLICTING): 2 of 81 claims.

## Decomposition: 60 synthetic paragraphs of 3 claims (`qwen35-4b-w8a8`)

| claims recovered | extra claims | hedge changed | negation changed | same verdict as the original claim | decompose P50 / P95 s |
|---|---|---|---|---|---|
| 163/180 (91%) | 4 | 0 | 2 | 159/163 (98%) | 2.18 / 2.95 |

Examples:

- **in:** Glycan adaptation is rarely observed in the B-cell repertoire. APOE4 expression in iPSC-derived neurons results in decreased tau phosphorylation. Sn is present on mature DCs during inflammation in vivo.
  - Glycan adaptation is rarely observed in the B-cell repertoire.
  - APOE4 expression in iPSC-derived neurons results in decreased tau phosphorylation.
  - Sn is present on mature DCs during inflammation in vivo.
- **in:** Deletion of ATM and Rad3 related protein is not predictive of acute tissue loss. Active Ly49Q prevents neutrophil polarization. Lice attenuated SIV vaccines induce a stronger antigen-specific T cell response in lymph node cells.
  - Deletion of the ATM and Rad3 related protein is not predictive of acute tissue loss.
  - Active Ly49Q prevents neutrophil polarization.
  - Lice attenuated SIV vaccines induce a stronger antigen-specific T cell response in lymph node cells.
- **in:** Human embryonic stem cells have the capacity to give rise to differentiated progeny representative of all three embryonic germ layers. ER-localized phosphatase Sac1 processes PI4P through coordination with OSBP and the endosome-localized protein sorting nexin 2. Lamins are found within the inner layer of the nuclear membrane of all cells.
  - Human embryonic stem cells have the capacity to give rise to differentiated progeny representative of all three embryonic germ layers.
  - The ER-localized phosphatase Sac1 processes PI4P through coordination with OSBP.
  - The ER-localized phosphatase Sac1 processes PI4P through coordination with the endosome-localized protein sorting nexin 2.
  - Lamins are found within the inner layer of the nuclear membrane of all cells.
