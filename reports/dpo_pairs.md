# DPO preference pairs (cross-fitted held-out mistakes)

2139 pairs from 11414 train examples (18.7% held-out error rate).

| dataset | gold -> predicted | pairs |
|---|---|---|
| healthver | NEI->SUPPORTS | 542 |
| healthver | NEI->REFUTES | 388 |
| healthver | SUPPORTS->REFUTES | 321 |
| healthver | REFUTES->SUPPORTS | 300 |
| healthver | SUPPORTS->NEI | 290 |
| healthver | REFUTES->NEI | 190 |
| scifact | SUPPORTS->NEI | 30 |
| scifact | NEI->REFUTES | 22 |
| scifact | NEI->SUPPORTS | 22 |
| scifact | REFUTES->SUPPORTS | 15 |
| scifact | SUPPORTS->REFUTES | 12 |
| scifact | REFUTES->NEI | 7 |
