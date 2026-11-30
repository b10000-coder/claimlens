# Verifier comparison

### healthver/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| zeroshot-qwen35_4b | 1917 | 0.621 | 0.683 | 0.525 | 0.567 | 0.770 | 0.999 | – | 10.04 |
| sft-a-en-qwen35_4b | 1917 | 0.863 | 0.879 | 0.841 | 0.829 | 0.921 | 1.000 | – | 5.63 |
| sft-b-entr-qwen35_4b | 1917 | 0.847 | 0.866 | 0.810 | 0.813 | 0.918 | 1.000 | – | 5.05 |

### healthver_tr/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 1917 | 0.835 | 0.858 | 0.818 | 0.772 | 0.915 | 1.000 | – | 5.27 |
| sft-b-entr-qwen35_4b | 1917 | 0.818 | 0.844 | 0.789 | 0.755 | 0.910 | 1.000 | – | 5.35 |

### healthver_tt/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 1917 | 0.855 | 0.874 | 0.831 | 0.810 | 0.925 | 1.000 | – | 5.15 |

### scifact/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| zeroshot-qwen35_4b | 95 | 0.606 | 0.600 | 0.647 | 0.638 | 0.533 | 1.000 | 0.651 | 17.89 |
| sft-a-en-qwen35_4b | 95 | 0.791 | 0.800 | 0.759 | 0.780 | 0.835 | 1.000 | 0.779 | 12.37 |
| sft-b-entr-qwen35_4b | 95 | 0.813 | 0.821 | 0.764 | 0.821 | 0.854 | 1.000 | 0.758 | 10.67 |

### scifact_tr/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 95 | 0.794 | 0.811 | 0.760 | 0.769 | 0.851 | 1.000 | 0.694 | 11.34 |
| sft-b-entr-qwen35_4b | 95 | 0.824 | 0.832 | 0.745 | 0.865 | 0.863 | 1.000 | 0.727 | 11.00 |

### scifact_tt/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 95 | 0.800 | 0.811 | 0.750 | 0.800 | 0.851 | 1.000 | 0.748 | 10.42 |
