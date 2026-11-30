# Verifier results: `sft-a-en-qwen35_4b-xling`

Model: `claimlens-sft-a`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver_tr/dev | 1917 | 0.835 | 0.858 | 0.818 | 0.772 | 0.915 | 100.0% | 0.0% | 0.0% | – | 5.27 | 6.10 |
| scifact_tr/dev | 95 | 0.794 | 0.811 | 0.760 | 0.769 | 0.851 | 100.0% | 0.0% | 0.0% | 0.694 | 11.34 | 19.11 |
| healthver_tt/dev | 1917 | 0.855 | 0.874 | 0.831 | 0.810 | 0.925 | 100.0% | 0.0% | 0.0% | – | 5.15 | 6.03 |
| scifact_tt/dev | 95 | 0.800 | 0.811 | 0.750 | 0.800 | 0.851 | 100.0% | 0.0% | 0.0% | 0.748 | 10.42 | 17.68 |

## Confusion matrices (rows = gold, columns = predicted)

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

**healthver_tt/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 454 | 47 | 32 |
| REFUTES | 47 | 319 | 25 |
| NEI | 59 | 31 | 903 |

**scifact_tt/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 21 | 1 | 6 |
| REFUTES | 3 | 16 | 2 |
| NEI | 4 | 2 | 40 |
