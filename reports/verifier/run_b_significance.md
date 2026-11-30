# run_b significance (paired bootstrap over claims, 95% CI)

Delta = macro-F1(b) - macro-F1(a). Claims, not evidence pairs, are resampled.
NEI→SUP: evidence was insufficient but the model said SUPPORTS (the riskiest error).

| question | a | b | delta | 95% CI | p | claims | NEI→SUP a | NEI→SUP b |
|---|---|---|---|---|---|---|---|---|
| healthver: does TR training hurt English? | sft-a-en-qwen35_4b · healthver | sft-b-entr-qwen35_4b · healthver | -0.016 | [-0.040, +0.004] | 0.13 | 230 | 60 | 66 |
| scifact: does TR training hurt English? | sft-a-en-qwen35_4b · scifact | sft-b-entr-qwen35_4b · scifact | +0.021 | [-0.041, +0.087] | 0.54 | 81 | 5 | 3 |
| healthver: TR, Run B vs Run A direct | sft-a-en-qwen35_4b-xling · healthver_tr | sft-b-entr-qwen35_4b · healthver_tr | -0.017 | [-0.044, +0.009] | 0.21 | 230 | 69 | 62 |
| healthver: TR, translate-test vs Run A direct | sft-a-en-qwen35_4b-xling · healthver_tr | sft-a-en-qwen35_4b-xling · healthver_tt | +0.020 | [-0.009, +0.052] | 0.17 | 230 | 69 | 59 |
| healthver: TR, translate-test vs Run B | sft-b-entr-qwen35_4b · healthver_tr | sft-a-en-qwen35_4b-xling · healthver_tt | +0.037 | [+0.005, +0.074] | 0.03 | 230 | 62 | 59 |
| healthver: language gap, Run A TR vs EN | sft-a-en-qwen35_4b · healthver | sft-a-en-qwen35_4b-xling · healthver_tr | -0.029 | [-0.056, -0.004] | 0.02 | 230 | 60 | 69 |
| scifact: TR, Run B vs Run A direct | sft-a-en-qwen35_4b-xling · scifact_tr | sft-b-entr-qwen35_4b · scifact_tr | +0.031 | [-0.039, +0.107] | 0.37 | 81 | 1 | 2 |
| scifact: TR, translate-test vs Run A direct | sft-a-en-qwen35_4b-xling · scifact_tr | sft-a-en-qwen35_4b-xling · scifact_tt | +0.007 | [-0.045, +0.069] | 0.82 | 81 | 1 | 4 |
| scifact: TR, translate-test vs Run B | sft-b-entr-qwen35_4b · scifact_tr | sft-a-en-qwen35_4b-xling · scifact_tt | -0.024 | [-0.091, +0.042] | 0.47 | 81 | 2 | 4 |
| scifact: language gap, Run A TR vs EN | sft-a-en-qwen35_4b · scifact | sft-a-en-qwen35_4b-xling · scifact_tr | +0.002 | [-0.065, +0.062] | 0.97 | 81 | 5 | 1 |

p < 0.05 and a CI that excludes 0: the difference is unlikely to be noise.
