# Verifier results: `serve-sft-a-fp16`

Model: `claimlens-sft-a-fp16`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.863 | 0.879 | 0.841 | 0.829 | 0.921 | 100.0% | 0.0% | 0.0% | – | 5.78 | 6.78 |
| scifact/dev | 95 | 0.791 | 0.800 | 0.759 | 0.780 | 0.835 | 100.0% | 0.0% | 0.0% | 0.779 | 12.46 | 22.19 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 454 | 44 | 35 |
| REFUTES | 33 | 332 | 26 |
| NEI | 60 | 34 | 899 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 22 | 1 | 5 |
| REFUTES | 3 | 16 | 2 |
| NEI | 5 | 3 | 38 |
