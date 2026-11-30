# Calibration and selective prediction (dev)

## sft-a-en-qwen35_4b-cal

Label log-probs recovered for 100.0% of English examples; their argmax matches the generated label in 100.0%. Temperature (fit on all English dev claims): 4.57; cross-fitted folds: 4.66 / 4.39.

| claims | ECE raw | ECE temperature | ECE isotonic | AUROC (error detection) |
|---|---|---|---|---|
| English (cross-fitted calibrators) | 0.096 | 0.082 | 0.038 | 0.750 |
| Turkish (English calibrators unchanged) | 0.109 | 0.077 | 0.009 | 0.767 |

AUROC: how well confidence separates correct from wrong verdicts (0.5 = no signal);
it decides how useful the review route is. ECE: how far the stated confidence is
from the observed accuracy.

Selective prediction, English claims (calibrated confidence; the rest goes to human review):

Macro-F1 at low coverage is misleading: the most confident verdicts are mostly NEI,
so some classes nearly vanish from the kept set. Accuracy is the metric to read.

| coverage | threshold | accuracy | macro-F1 | NEI→SUPPORTS kept |
|---|---|---|---|---|
| 100% | 0.461 | 0.876 | 0.860 | 65 |
| 90% | 0.595 | 0.903 | 0.887 | 47 |
| 80% | 0.653 | 0.923 | 0.904 | 34 |
| 70% | 0.699 | 0.929 | 0.891 | 20 |
| 60% | 0.745 | 0.935 | 0.833 | 11 |
| 50% | 0.860 | 0.933 | 0.427 | 0 |

Reliability (English, calibrated):

| bin | n | confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 29 | 0.482 | 0.448 |
| 0.5-0.6 | 187 | 0.560 | 0.679 |
| 0.6-0.7 | 393 | 0.654 | 0.807 |
| 0.7-0.8 | 319 | 0.740 | 0.912 |
| 0.8-0.9 | 104 | 0.838 | 0.933 |
| 0.9-1.0 | 980 | 0.953 | 0.936 |

## dpo-a-qwen35_4b-cal

Label log-probs recovered for 100.0% of English examples; their argmax matches the generated label in 100.0%. Temperature (fit on all English dev claims): 8.33; cross-fitted folds: 8.85 / 8.00.

| claims | ECE raw | ECE temperature | ECE isotonic | AUROC (error detection) |
|---|---|---|---|---|
| English (cross-fitted calibrators) | 0.125 | 0.016 | 0.016 | 0.736 |
| Turkish (English calibrators unchanged) | 0.141 | 0.035 | 0.019 | 0.746 |

AUROC: how well confidence separates correct from wrong verdicts (0.5 = no signal);
it decides how useful the review route is. ECE: how far the stated confidence is
from the observed accuracy.

Selective prediction, English claims (calibrated confidence; the rest goes to human review):

Macro-F1 at low coverage is misleading: the most confident verdicts are mostly NEI,
so some classes nearly vanish from the kept set. Accuracy is the metric to read.

| coverage | threshold | accuracy | macro-F1 | NEI→SUPPORTS kept |
|---|---|---|---|---|
| 100% | 0.422 | 0.872 | 0.855 | 60 |
| 90% | 0.798 | 0.898 | 0.879 | 51 |
| 80% | 0.854 | 0.908 | 0.866 | 40 |
| 70% | 0.883 | 0.919 | 0.822 | 30 |
| 60% | 0.893 | 0.929 | 0.783 | 28 |
| 50% | 0.896 | 0.928 | 0.760 | 26 |

Reliability (English, calibrated):

| bin | n | confidence | accuracy |
|---|---|---|---|
| 0.4-0.5 | 17 | 0.467 | 0.294 |
| 0.5-0.6 | 24 | 0.542 | 0.625 |
| 0.6-0.7 | 40 | 0.653 | 0.650 |
| 0.7-0.8 | 124 | 0.763 | 0.685 |
| 0.8-0.9 | 1058 | 0.878 | 0.890 |
| 0.9-1.0 | 749 | 0.917 | 0.911 |
