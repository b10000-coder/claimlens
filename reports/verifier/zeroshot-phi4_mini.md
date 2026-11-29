# Verifier results: `zeroshot-phi4_mini`

Model: `microsoft/Phi-4-mini-instruct`. Unparseable outputs are counted as NEI.

| dataset | n | macro-F1 | accuracy | F1 SUP | F1 REF | F1 NEI | parse ok | recovered | failed | rationale F1 | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| healthver/dev | 1917 | 0.511 | 0.619 | 0.548 | 0.263 | 0.722 | 100.0% | 0.0% | 0.0% | – | 5.41 | 7.84 |
| scifact/dev | 95 | 0.574 | 0.579 | 0.554 | 0.545 | 0.622 | 100.0% | 0.0% | 0.0% | 0.670 | 13.01 | 22.65 |

## Confusion matrices (rows = gold, columns = predicted)

**healthver/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 275 | 12 | 246 |
| REFUTES | 65 | 63 | 263 |
| NEI | 130 | 14 | 849 |

**scifact/dev**

| gold \ pred | SUPPORTS | REFUTES | NEI |
|---|---|---|---|
| SUPPORTS | 23 | 2 | 3 |
| REFUTES | 10 | 9 | 2 |
| NEI | 22 | 1 | 23 |
