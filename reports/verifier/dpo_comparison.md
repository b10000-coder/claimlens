# Verifier comparison

### healthver/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b | 1917 | 0.863 | 0.879 | 0.841 | 0.829 | 0.921 | 1.000 | – | 5.63 |
| dpo-a-qwen35_4b | 1917 | 0.858 | 0.876 | 0.840 | 0.813 | 0.920 | 1.000 | – | 5.05 |

### healthver_tr/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 1917 | 0.835 | 0.858 | 0.818 | 0.772 | 0.915 | 1.000 | – | 5.27 |
| dpo-a-qwen35_4b | 1917 | 0.837 | 0.861 | 0.831 | 0.769 | 0.912 | 1.000 | – | 5.50 |

### healthver_tt/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 1917 | 0.855 | 0.874 | 0.831 | 0.810 | 0.925 | 1.000 | – | 5.15 |

### scifact/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b | 95 | 0.791 | 0.800 | 0.759 | 0.780 | 0.835 | 1.000 | 0.779 | 12.37 |
| dpo-a-qwen35_4b | 95 | 0.795 | 0.800 | 0.759 | 0.800 | 0.826 | 1.000 | 0.777 | 11.36 |

### scifact_tr/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 95 | 0.794 | 0.811 | 0.760 | 0.769 | 0.851 | 1.000 | 0.694 | 11.34 |
| dpo-a-qwen35_4b | 95 | 0.759 | 0.779 | 0.735 | 0.718 | 0.824 | 1.000 | 0.667 | 11.24 |

### scifact_tt/dev

| run | n | macro-F1 | acc | F1 SUP | F1 REF | F1 NEI | parse ok | rationale F1 | p50 s |
|---|---|---|---|---|---|---|---|---|---|
| sft-a-en-qwen35_4b-xling | 95 | 0.800 | 0.811 | 0.750 | 0.800 | 0.851 | 1.000 | 0.748 | 10.42 |
