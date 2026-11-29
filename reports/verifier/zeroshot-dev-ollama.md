# Verifier results: `zeroshot-dev-ollama`

Model: `qwen3.5:4b`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 20 | 0.431 | 0.600 | 0.625 | 0.000 | 0.667 | 100.0% | 0.0% | 0.0% | – | 4.88 | 5.70 |
| scifact/test | 20 | 0.663 | 0.700 | 0.842 | 0.545 | 0.600 | 100.0% | 0.0% | 0.0% | 0.560 | 6.67 | 8.14 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 5 | 1 | 5 |
| REFUTES | 0 | 0 | 1 |
| NEI | 0 | 1 | 7 |

**scifact/test**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 8 | 0 | 0 |
| REFUTES | 2 | 3 | 1 |
| NEI | 1 | 2 | 3 |
