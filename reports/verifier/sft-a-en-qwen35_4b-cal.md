# Verifier results: `sft-a-en-qwen35_4b-cal`

Model: `claimlens-sft-a`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.864 | 0.879 | 0.842 | 0.829 | 0.921 | 100.0% | 0.0% | 0.0% | – | 5.17 | 6.13 |
| scifact/dev | 95 | 0.791 | 0.800 | 0.759 | 0.780 | 0.835 | 100.0% | 0.0% | 0.0% | 0.779 | 11.09 | 19.75 |
| healthver_tr/dev | 1917 | 0.835 | 0.858 | 0.818 | 0.772 | 0.915 | 100.0% | 0.0% | 0.0% | – | 5.37 | 6.22 |
| scifact_tr/dev | 95 | 0.794 | 0.811 | 0.760 | 0.769 | 0.851 | 100.0% | 0.0% | 0.0% | 0.694 | 11.23 | 17.13 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 455 | 44 | 34 |
| REFUTES | 33 | 332 | 26 |
| NEI | 60 | 34 | 899 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 22 | 1 | 5 |
| REFUTES | 3 | 16 | 2 |
| NEI | 5 | 3 | 38 |

**healthver_tr/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 458 | 46 | 29 |
| REFUTES | 60 | 294 | 37 |
| NEI | 69 | 31 | 893 |

**scifact_tr/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 19 | 1 | 8 |
| REFUTES | 2 | 15 | 4 |
| NEI | 1 | 2 | 43 |
