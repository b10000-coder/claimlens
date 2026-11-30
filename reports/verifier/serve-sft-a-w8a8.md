# Verifier results: `serve-sft-a-w8a8`

Model: `claimlens-sft-a-w8a8`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.858 | 0.873 | 0.835 | 0.822 | 0.916 | 100.0% | 0.0% | 0.0% | – | 4.33 | 5.13 |
| scifact/dev | 95 | 0.816 | 0.821 | 0.772 | 0.829 | 0.848 | 100.0% | 0.0% | 0.0% | 0.774 | 9.69 | 15.03 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 453 | 45 | 35 |
| REFUTES | 34 | 331 | 26 |
| NEI | 65 | 38 | 890 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 22 | 0 | 6 |
| REFUTES | 3 | 17 | 1 |
| NEI | 4 | 3 | 39 |
