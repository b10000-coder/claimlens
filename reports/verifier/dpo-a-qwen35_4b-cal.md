# Verifier results: `dpo-a-qwen35_4b-cal`

Model: `claimlens-dpo-a`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.858 | 0.876 | 0.840 | 0.813 | 0.920 | 100.0% | 0.0% | 0.0% | – | 4.92 | 5.78 |
| scifact/dev | 95 | 0.795 | 0.800 | 0.759 | 0.800 | 0.826 | 100.0% | 0.0% | 0.0% | 0.777 | 10.28 | 16.58 |
| healthver_tr/dev | 1917 | 0.837 | 0.861 | 0.831 | 0.769 | 0.912 | 100.0% | 0.0% | 0.0% | – | 5.22 | 6.12 |
| scifact_tr/dev | 95 | 0.759 | 0.779 | 0.735 | 0.718 | 0.824 | 100.0% | 0.0% | 0.0% | 0.667 | 10.04 | 16.58 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 453 | 44 | 36 |
| REFUTES | 37 | 320 | 34 |
| NEI | 55 | 32 | 906 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 22 | 0 | 6 |
| REFUTES | 3 | 16 | 2 |
| NEI | 5 | 3 | 38 |

**healthver_tr/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 460 | 38 | 35 |
| REFUTES | 54 | 284 | 53 |
| NEI | 60 | 26 | 907 |

**scifact_tr/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 18 | 1 | 9 |
| REFUTES | 2 | 14 | 5 |
| NEI | 1 | 3 | 42 |
