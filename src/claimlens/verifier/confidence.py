"""Label confidence from token log-probs, calibration metrics and temperature scaling.

The verifier writes `{"rationale": [...], "label": "<LABEL>"}`. At the first token of
the label value, the top-k alternatives give the model's distribution over labels
(conditioned on the rationale it chose). Labels have distinct first tokens, so each
alternative maps to at most one label; probabilities are renormalised over the labels.
"""

import math
import re
from collections.abc import Sequence

from claimlens.data.schema import Label

LABELS = [label.value for label in Label]
_LABEL_KEY = re.compile(r'"label"\s*:\s*"')


def label_distribution(tokens: Sequence[tuple[str, dict[str, float]]]) -> dict[str, float] | None:
    """P(label) from [(token, {alternative: logprob})], or None if not recoverable."""
    text = "".join(t for t, _ in tokens)
    m = _LABEL_KEY.search(text)
    if not m:
        return None
    start = m.end()  # character offset where the label value begins
    pos = 0
    for token, alts in tokens:
        if pos + len(token) > start:
            before = text[pos:start]  # part of this token that precedes the label (e.g. '"')
            mass = dict.fromkeys(LABELS, 0.0)
            for alt, lp in (alts or {token: 0.0}).items():
                if not alt.startswith(before):
                    continue
                prefix = alt[len(before) :].rstrip('"').strip()
                hits = [
                    lab
                    for lab in LABELS
                    if prefix and (lab.startswith(prefix) or prefix.startswith(lab))
                ]
                if len(hits) == 1:
                    mass[hits[0]] += math.exp(lp)
            total = sum(mass.values())
            return {k: v / total for k, v in mass.items()} if total > 0 else None
        pos += len(token)
    return None


def apply_temperature(probs: dict[str, float], t: float) -> dict[str, float]:
    """Softmax(log p / T) over the labels (T > 1 softens, T < 1 sharpens)."""
    logits = {k: math.log(max(v, 1e-12)) / t for k, v in probs.items()}
    top = max(logits.values())
    exp = {k: math.exp(v - top) for k, v in logits.items()}
    z = sum(exp.values())
    return {k: v / z for k, v in exp.items()}


def nll(probs: Sequence[dict[str, float]], gold: Sequence[str]) -> float:
    return -sum(math.log(max(p[g], 1e-12)) for p, g in zip(probs, gold, strict=True)) / len(gold)


def fit_temperature(probs: Sequence[dict[str, float]], gold: Sequence[str]) -> float:
    """Temperature minimising NLL on a log-spaced grid (one parameter: no optimiser needed)."""
    grid = [math.exp(x / 50) for x in range(-100, 151)]  # ~0.14 .. ~20
    return min(grid, key=lambda t: nll([apply_temperature(p, t) for p in probs], gold))


def ece(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> dict:
    """Expected calibration error with equal-width bins, plus the bins for a diagram."""
    bins = []
    n = len(confidence)
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidence) if lo < c <= hi or (b == 0 and c == 0)]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        conf = sum(confidence[i] for i in idx) / len(idx)
        total += len(idx) / n * abs(acc - conf)
        bins.append({"lo": lo, "hi": hi, "n": len(idx), "accuracy": acc, "confidence": conf})
    return {"ece": total, "bins": bins}


def risk_coverage(
    confidence: Sequence[float], correct: Sequence[bool], coverages: Sequence[float]
) -> list[dict]:
    """Accuracy on the most confident fraction kept; the rest goes to human review."""
    order = sorted(range(len(confidence)), key=lambda i: -confidence[i])
    out = []
    for cov in coverages:
        k = max(1, round(cov * len(order)))
        kept = order[:k]
        out.append(
            {
                "coverage": cov,
                "kept": k,
                "threshold": confidence[kept[-1]],
                "accuracy": sum(correct[i] for i in kept) / k,
                "kept_ids": kept,
            }
        )
    return out


def fit_isotonic(confidence: Sequence[float], correct: Sequence[bool]):
    """Monotone map confidence -> P(correct) by pool-adjacent-violators.

    Non-parametric, so it can fix a mis-shaped reliability curve that a single
    temperature cannot; monotone, so the ranking (and risk-coverage) is unchanged.
    Returns a function; inputs between fitted blocks take the next block's value.
    """
    import bisect

    order = sorted(range(len(confidence)), key=lambda i: confidence[i])
    blocks: list[list[float]] = []  # [upper confidence, sum correct, count]
    for i in order:
        blocks.append([confidence[i], float(correct[i]), 1.0])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
            hi, s, n = blocks.pop()
            blocks[-1] = [hi, blocks[-1][1] + s, blocks[-1][2] + n]
    uppers = [b[0] for b in blocks]
    values = [b[1] / b[2] for b in blocks]

    def predict(c: float) -> float:
        return values[min(bisect.bisect_left(uppers, c), len(values) - 1)]

    return predict


def auroc(confidence: Sequence[float], correct: Sequence[bool]) -> float:
    """P(a random correct verdict is more confident than a random wrong one); ties = 1/2."""
    pos = [c for c, ok in zip(confidence, correct, strict=True) if ok]
    neg = [c for c, ok in zip(confidence, correct, strict=True) if not ok]
    if not pos or not neg:
        return float("nan")
    ranked = sorted([(c, 1) for c in pos] + [(c, 0) for c in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        rank_sum += avg_rank * sum(lab for _, lab in ranked[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
