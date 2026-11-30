# Verifier results: `sft-b-entr-qwen35_4b`

Model: `claimlens-sft-b`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.847 | 0.866 | 0.810 | 0.813 | 0.918 | 100.0% | 0.0% | 0.0% | – | 5.05 | 6.02 |
| scifact/dev | 95 | 0.813 | 0.821 | 0.764 | 0.821 | 0.854 | 100.0% | 0.0% | 0.0% | 0.758 | 10.67 | 18.24 |
| healthver_tr/dev | 1917 | 0.818 | 0.844 | 0.789 | 0.755 | 0.910 | 100.0% | 0.0% | 0.0% | – | 5.35 | 6.25 |
| scifact_tr/dev | 95 | 0.824 | 0.832 | 0.745 | 0.865 | 0.863 | 100.0% | 0.0% | 0.0% | 0.727 | 11.00 | 17.55 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 428 | 67 | 38 |
| REFUTES | 30 | 333 | 28 |
| NEI | 66 | 28 | 899 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 21 | 0 | 7 |
| REFUTES | 3 | 16 | 2 |
| NEI | 3 | 2 | 41 |

**healthver_tr/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 421 | 72 | 40 |
| REFUTES | 51 | 305 | 35 |
| NEI | 62 | 40 | 891 |

**scifact_tr/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 19 | 0 | 9 |
| REFUTES | 2 | 16 | 3 |
| NEI | 2 | 0 | 44 |
