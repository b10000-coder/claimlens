"""Classification metrics for verdicts (no sklearn dependency)."""

from collections import Counter
from collections.abc import Sequence

from claimlens.data.schema import Label

LABELS = [Label.SUPPORTS, Label.REFUTES, Label.NEI]


def classification_metrics(gold: Sequence[Label], pred: Sequence[Label]) -> dict:
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    pairs = Counter(zip(gold, pred, strict=True))
    out: dict = {"n": len(gold)}
    f1s = []
    for label in LABELS:
        tp = pairs[(label, label)]
        fp = sum(c for (g, p), c in pairs.items() if p == label and g != label)
        fn = sum(c for (g, p), c in pairs.items() if g == label and p != label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[f"{label.value}_precision"] = prec
        out[f"{label.value}_recall"] = rec
        out[f"{label.value}_f1"] = f1
        f1s.append(f1)
    out["macro_f1"] = sum(f1s) / len(f1s)
    out["accuracy"] = sum(pairs[(lab, lab)] for lab in LABELS) / len(gold) if gold else 0.0
    out["confusion"] = {g.value: {p.value: pairs[(g, p)] for p in LABELS} for g in LABELS}
    return out
