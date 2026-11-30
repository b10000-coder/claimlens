# dpo significance (paired bootstrap over claims, 95% CI)

Delta = macro-F1(b) - macro-F1(a). Claims, not evidence pairs, are resampled.
NEI→SUP: evidence was insufficient but the model said SUPPORTS (the riskiest error).

| question | a | b | delta | 95% CI | p | claims | NEI→SUP a | NEI→SUP b |
|---|---|---|---|---|---|---|---|---|
| healthver: DPO vs Run A | sft-a-en-qwen35_4b · healthver | dpo-a-qwen35_4b · healthver | -0.005 | [-0.014, +0.002] | 0.18 | 230 | 60 | 55 |
| scifact: DPO vs Run A | sft-a-en-qwen35_4b · scifact | dpo-a-qwen35_4b · scifact | +0.003 | [+0.000, +0.015] | 0.71 | 81 | 5 | 5 |
| healthver: TR, DPO vs Run A | sft-a-en-qwen35_4b-xling · healthver_tr | dpo-a-qwen35_4b · healthver_tr | +0.003 | [-0.009, +0.014] | 0.69 | 230 | 69 | 60 |
| scifact: TR, DPO vs Run A | sft-a-en-qwen35_4b-xling · scifact_tr | dpo-a-qwen35_4b · scifact_tr | -0.035 | [-0.100, +0.018] | 0.23 | 81 | 1 | 1 |

p < 0.05 and a CI that excludes 0: the difference is unlikely to be noise.
