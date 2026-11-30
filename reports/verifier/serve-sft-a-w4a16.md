# Verifier results: `serve-sft-a-w4a16`

Model: `claimlens-sft-a-w4a16`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.842 | 0.858 | 0.814 | 0.809 | 0.904 | 100.0% | 0.0% | 0.0% | – | 5.43 | 6.46 |
| scifact/dev | 95 | 0.810 | 0.821 | 0.814 | 0.762 | 0.854 | 100.0% | 0.0% | 0.0% | 0.792 | 11.96 | 20.37 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 452 | 45 | 36 |
| REFUTES | 42 | 322 | 27 |
| NEI | 84 | 38 | 871 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 24 | 1 | 3 |
| REFUTES | 3 | 16 | 2 |
| NEI | 4 | 4 | 38 |
