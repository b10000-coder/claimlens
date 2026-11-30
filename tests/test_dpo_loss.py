import math

import pytest

torch = pytest.importorskip("torch")

from claimlens.training.dpo_loss import completion_logps, dpo_loss  # noqa: E402


def test_completion_logps_counts_only_label_tokens():
    vocab = 4
    logits = torch.zeros(1, 5, vocab)  # uniform -> each token has log(1/4)
    labels = torch.tensor([[-100, -100, -100, 2, 3]])  # 2 completion tokens
    logp, n = completion_logps(logits, labels)
    assert n.item() == 2
    assert logp.item() == pytest.approx(2 * math.log(1 / vocab))


def test_completion_logps_uses_the_previous_position():
    logits = torch.full((1, 3, 3), -10.0)
    logits[0, 1, 2] = 10.0  # position 1 strongly predicts token 2 at position 2
    labels = torch.tensor([[-100, -100, 2]])
    logp, _ = completion_logps(logits, labels)
    assert logp.item() > -1e-3


def test_dpo_loss_is_log2_at_start_and_falls_when_chosen_gains():
    zero = torch.zeros(3)
    loss, cr, rr = dpo_loss(zero, zero, zero, zero, beta=0.1)
    assert torch.allclose(loss, torch.full((3,), math.log(2)))
    better, _, _ = dpo_loss(torch.ones(3), -torch.ones(3), zero, zero, beta=0.1)
    assert (better < loss).all()
