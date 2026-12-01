# Verifier results: `final-test-w8a8`

Model: `claimlens-sft-a-w8a8`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/test | 1823 | 0.838 | 0.841 | 0.822 | 0.821 | 0.871 | 100.0% | 0.0% | 0.0% | – | 4.50 | 5.20 |
| scifact/test | 340 | 0.840 | 0.850 | 0.879 | 0.789 | 0.853 | 100.0% | 0.0% | 0.0% | 0.751 | 10.32 | 16.96 |
| healthver_tr/test | 1823 | 0.824 | 0.828 | 0.805 | 0.800 | 0.866 | 100.0% | 0.0% | 0.0% | – | 4.77 | 5.46 |
| scifact_tr/test | 340 | 0.777 | 0.797 | 0.835 | 0.676 | 0.820 | 100.0% | 0.0% | 0.0% | 0.753 | 10.50 | 16.22 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/test**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 543 | 51 | 77 |
| REFUTES | 47 | 348 | 30 |
| NEI | 60 | 24 | 643 |

**scifact/test**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 120 | 9 | 9 |
| REFUTES | 3 | 56 | 12 |
| NEI | 12 | 6 | 113 |

**healthver_tr/test**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 554 | 45 | 72 |
| REFUTES | 73 | 325 | 27 |
| NEI | 78 | 18 | 631 |

**scifact_tr/test**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 116 | 12 | 10 |
| REFUTES | 9 | 46 | 16 |
| NEI | 15 | 7 | 109 |
