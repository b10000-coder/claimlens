# Final evaluation on the held-out test sets

Run once, with every setting frozen on dev: Run A served as W8A8, temperature 4.48 and review threshold 0.644 (80% coverage on dev), aggregation tau = 0, top-3 retrieval. Nothing was changed after seeing these numbers.

## Verifier (oracle evidence)

| dataset | dev macro-F1 | test macro-F1 (95% CI over claims) | test accuracy | test pairs |
|---|---|---|---|---|
| healthver | 0.862 | **0.838** [0.799, 0.874] | 0.841 | 1823 |
| scifact | 0.802 | **0.840** [0.794, 0.881] | 0.850 | 340 |
| healthver_tr | – | **0.824** [0.786, 0.861] | 0.828 | 1823 |
| scifact_tr | – | **0.777** [0.722, 0.824] | 0.797 | 340 |

## Routing with the dev threshold

| claims | split | coverage | accuracy all → kept | NEI→SUPPORTS all → kept | ECE raw → temperature | AUROC |
|---|---|---|---|---|---|---|
| English | dev | 80% | 0.874 → 0.922 | 65 → 37 | 0.096 → 0.077 | 0.746 |
| English | test | 78% | 0.843 → 0.880 | 72 → 37 | 0.122 → 0.118 | 0.643 |
| Turkish | test | 71% | 0.823 → 0.870 | 93 → 42 | 0.125 → 0.117 | 0.648 |

## Claim-level verdicts, HealthVer test (oracle evidence)

230 claims; gold: SUPPORTS 74, REFUTES 39, CONFLICTING 70, NEI 47.

| aggregation | 4-class macro-F1 | CONFLICTING P / R |
|---|---|---|
| majority vote | 0.497 | – |
| any SUPPORTS / REFUTES abstract counts (tau = 0) | 0.784 | 0.84 / 0.83 |

Δ vs majority: +0.287 [+0.244, +0.325] (dev: +0.244).

## Full pipeline, SciFact test (300 claims, all 5,183 abstracts)

| evidence | evidence recall | claim macro-F1 | Δ vs oracle (95% CI) | abstract label F1 |
|---|---|---|---|---|
| oracle | 1.00 | 0.827 | – | 0.841 |
| retrieved top-1 | 0.80 | 0.802 | -0.025 [-0.057, +0.005] | 0.687 |
| retrieved top-3 | 0.90 | 0.808 | -0.019 [-0.054, +0.014] | 0.636 |
| retrieved top-5 | 0.94 | 0.796 | -0.032 [-0.064, -0.001] | 0.600 |

Latency, one claim at a time (P50 / P95 s): retrieve 2.00 / 2.18, verify 1.47 / 2.17, total 3.48 / 4.29.
