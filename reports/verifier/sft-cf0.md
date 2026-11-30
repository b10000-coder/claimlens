# Verifier results: `sft-cf0`

Model: `claimlens-cf0`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver_f0/train | 5280 | 0.801 | 0.807 | 0.811 | 0.767 | 0.826 | 100.0% | 0.0% | 0.0% | – | 5.57 | 6.27 |
| scifact_f0/train | 422 | 0.855 | 0.863 | 0.891 | 0.818 | 0.856 | 100.0% | 0.0% | 0.0% | 0.749 | 13.08 | 20.05 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver_f0/train**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 1622 | 159 | 116 |
| REFUTES | 147 | 938 | 78 |
| NEI | 334 | 187 | 1699 |

**scifact_f0/train**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 155 | 5 | 10 |
| REFUTES | 7 | 72 | 3 |
| NEI | 16 | 17 | 137 |
