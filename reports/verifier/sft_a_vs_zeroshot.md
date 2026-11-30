# Verifier comparison

### healthver/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| zeroshot-qwen35_4b | 1917 | 0.621 | 0.683 | 0.525 | 0.567 | 0.770 | 0.999 | – | 10.04 |
| sft-a-en-qwen35_4b | 1917 | 0.863 | 0.879 | 0.841 | 0.829 | 0.921 | 1.000 | – | 5.63 |

### scifact/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| zeroshot-qwen35_4b | 95 | 0.606 | 0.600 | 0.647 | 0.638 | 0.533 | 1.000 | 0.651 | 17.89 |
| sft-a-en-qwen35_4b | 95 | 0.791 | 0.800 | 0.759 | 0.780 | 0.835 | 1.000 | 0.779 | 12.37 |
