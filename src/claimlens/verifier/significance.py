"""Paired, cluster-level bootstrap for comparing two verifiers on the same examples.

HealthVer has ~8 evidence passages per claim, so examples are not independent: the
bootstrap resamples claims (clusters), not individual examples. Both systems are scored
on the same resample, so the confidence interval is for the difference itself.
"""

import random
from collections import defaultdict
from collections.abc import Sequence

from claimlens.data.schema import Label
from claimlens.verifier.metrics import classification_metrics


def base_id(example_id: str) -> str:
    """Language-independent id: 'x-tr-tt' and 'x-tr' both map to 'x'."""
    for suffix in ("-tt", "-tr"):
        if example_id.endswith(suffix):
            example_id = example_id[: -len(suffix)]
    return example_id


def macro_f1(gold: Sequence[Label], pred: Sequence[Label]) -> float:
    return classification_metrics(gold, pred)["macro_f1"]


def paired_bootstrap(
    gold: Sequence[Label],
    pred_a: Sequence[Label],
    pred_b: Sequence[Label],
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Macro-F1 of b minus a, with a 95% percentile CI and a two-sided p-value."""
    if not len(gold) == len(pred_a) == len(pred_b) == len(clusters):
        raise ValueError("all inputs must have the same length")
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        by_cluster[c].append(i)
    groups = list(by_cluster.values())
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        idx = [i for g in rng.choices(groups, k=len(groups)) for i in g]
        g = [gold[i] for i in idx]
        deltas.append(macro_f1(g, [pred_b[i] for i in idx]) - macro_f1(g, [pred_a[i] for i in idx]))
    deltas.sort()
    observed = macro_f1(gold, pred_b) - macro_f1(gold, pred_a)
    below = sum(d <= 0 for d in deltas) / n_boot
    above = sum(d >= 0 for d in deltas) / n_boot
    return {
        "delta": observed,
        "ci_low": deltas[int(0.025 * n_boot)],
        "ci_high": deltas[int(0.975 * n_boot) - 1],
        "p_value": min(1.0, 2 * min(below, above)),
        "n_examples": len(gold),
        "n_clusters": len(groups),
    }
