# Translation review (EN -> TR claims)

Reviewer(s): llm.

| group | rows | meaning kept | corrected | share kept | 95% CI |
|---|---|---|---|---|---|
| eval:healthver/dev | 183 | 159 | 24 | 87% | 81%-91% |
| eval:healthver/test | 184 | 173 | 11 | 94% | 90%-97% |
| eval:scifact/dev | 69 | 57 | 12 | 83% | 72%-90% |
| eval:scifact/test | 262 | 226 | 36 | 86% | 82%-90% |

`flagged`: failed an automatic consistency check. `random`: uniform sample of
translations that passed the checks (estimates the quality of unreviewed ones).
`eval:*`: every remaining claim of the evaluation splits.
