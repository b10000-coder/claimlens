# Calibration and selective prediction (dev)

## sft-a-w8a8-cal

Label log-probs recovered for 100.0% of English examples; their argmax matches the generated label in 99.9%. Temperature (fit on all English dev claims): 4.48; cross-fitted folds: 4.57 / 4.31.

| claims | ECE raw | ECE temperature | ECE isotonic | AUROC (error detection) |
|---|---|---|---|---|
| English (cross-fitted calibrators) | 0.096 | 0.076 | 0.041 | 0.744 |
| Turkish | not run | | | |

AUROC: how well confidence separates correct from wrong verdicts (0.5 = no signal);
it decides how useful the review route is. ECE: how far the stated confidence is
from the observed accuracy.

Selective prediction, English claims (calibrated confidence; the rest goes to human review):

Macro-F1 at low coverage is misleading: the most confident verdicts are mostly NEI,
so some classes nearly vanish from the kept set. Accuracy is the metric to read.

| coverage | threshold | accuracy | macro-F1 | NEI→SUPPORTS kept |
|---|---|---|---|---|
| 100% | 0.464 | 0.874 | 0.859 | 65 |
| 90% | 0.592 | 0.902 | 0.887 | 47 |
| 80% | 0.647 | 0.923 | 0.906 | 33 |
| 70% | 0.695 | 0.929 | 0.897 | 21 |
| 60% | 0.741 | 0.932 | 0.833 | 12 |
| 50% | 0.847 | 0.936 | 0.480 | 0 |

Reliability (English, calibrated):

| bin | n | confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 35 | 0.484 | 0.514 |
| 0.5-0.6 | 189 | 0.559 | 0.661 |
| 0.6-0.7 | 404 | 0.653 | 0.819 |
| 0.7-0.8 | 307 | 0.739 | 0.902 |
| 0.8-0.9 | 131 | 0.845 | 0.885 |
| 0.9-1.0 | 946 | 0.953 | 0.943 |
