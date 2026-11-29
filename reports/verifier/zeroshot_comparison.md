# Zero-shot verifier comparison

### healthver/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| zeroshot-phi4_mini | 1917 | 0.511 | 0.619 | 0.548 | 0.263 | 0.722 | 1.000 | – | 5.41 |
| zeroshot-qwen35_4b | 1917 | 0.621 | 0.683 | 0.525 | 0.567 | 0.770 | 0.999 | – | 10.04 |

### scifact/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| zeroshot-phi4_mini | 95 | 0.574 | 0.579 | 0.554 | 0.545 | 0.622 | 1.000 | 0.670 | 13.01 |
| zeroshot-qwen35_4b | 95 | 0.606 | 0.600 | 0.647 | 0.638 | 0.533 | 1.000 | 0.651 | 17.89 |
