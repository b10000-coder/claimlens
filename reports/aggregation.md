# Claim-level aggregation, healthver dev, oracle evidence (sft-a-en-qwen35_4b-cal)

230 claims; gold: SUPPORTS 56, REFUTES 44, CONFLICTING 60, NEI 70. Cross-fitted tau per fold: 0.6, 0.5.

| system | macro-F1 (4 classes) | CONFLICTING P / R | Δ vs majority (95% CI) |
|---|---|---|---|
| majority | 0.538 | 0.00 / 0.00 | – |
| tau=0 (any document) | 0.782 | 0.78 / 0.78 | +0.244 [+0.202, +0.286] |
| tau cross-fitted | 0.772 | 0.79 / 0.75 | +0.235 [+0.191, +0.277] |

Sweep over tau (all claims; for reading only, not for choosing):

| tau | 0.0 | 0.5 | 0.55 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 | 0.97 | 0.99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| macro-F1 | 0.782 | 0.782 | 0.772 | 0.772 | 0.777 | 0.772 | 0.763 | 0.758 | 0.753 | 0.725 | 0.687 | 0.607 | 0.412 |

Confusion, tau cross-fitted:

| gold \ pred | SUPPORTS | REFUTES | CONFLICTING | NEI |
|---|---|---|---|---|
| SUPPORTS | 40 | 5 | 7 | 4 |
| REFUTES | 3 | 35 | 4 | 2 |
| CONFLICTING | 7 | 8 | 45 | 0 |
| NEI | 8 | 2 | 1 | 59 |
