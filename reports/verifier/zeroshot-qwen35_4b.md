# Verifier results: `zeroshot-qwen35_4b`

Model: `Qwen/Qwen3.5-4B`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.621 | 0.683 | 0.525 | 0.567 | 0.770 | 99.9% | 0.0% | 0.1% | – | 10.04 | 12.30 |
| scifact/dev | 95 | 0.606 | 0.600 | 0.647 | 0.638 | 0.533 | 100.0% | 0.0% | 0.0% | 0.651 | 17.89 | 31.05 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 216 | 44 | 273 |
| REFUTES | 23 | 186 | 182 |
| NEI | 51 | 35 | 907 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 22 | 0 | 6 |
| REFUTES | 3 | 15 | 3 |
| NEI | 15 | 11 | 20 |
