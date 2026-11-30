# Verifier results: `sft-cf1`

Model: `claimlens-cf1`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver_f1/train | 5310 | 0.803 | 0.810 | 0.816 | 0.758 | 0.836 | 100.0% | 0.0% | 0.0% | – | 5.42 | 6.23 |
| scifact_f1/train | 402 | 0.875 | 0.876 | 0.876 | 0.868 | 0.880 | 100.0% | 0.0% | 0.0% | 0.757 | 13.23 | 19.22 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver_f1/train**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 1549 | 162 | 174 |
| REFUTES | 153 | 983 | 112 |
| NEI | 208 | 201 | 1768 |

**scifact_f1/train**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 145 | 7 | 20 |
| REFUTES | 8 | 79 | 4 |
| NEI | 6 | 5 | 128 |
