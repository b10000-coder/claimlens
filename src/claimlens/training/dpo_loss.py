"""DPO loss (Rafailov et al., 2023) with an optional NLL anchor on the chosen answer.

Implemented directly instead of through TRL's DPOTrainer so that tokenisation (chat
template, prompt masking) is exactly the one used for SFT and inference, and so the
training script does not depend on a fast-moving third-party API.
"""

import torch
import torch.nn.functional as F


def completion_logps(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed log-probability of the unmasked label tokens, and their count, per sequence.

    logits: [B, T, V] for the full input; labels: [B, T] with -100 on prompt and padding.
    Only the window that contains completion tokens goes through log_softmax.
    """
    logits, labels = logits[:, :-1], labels[:, 1:]  # position t predicts token t+1
    mask = labels != -100
    cols = mask.any(dim=0).nonzero()
    if len(cols) == 0:
        zeros = torch.zeros(labels.shape[0], device=logits.device)
        return zeros, zeros
    start = int(cols[0])
    logits, labels, mask = logits[:, start:], labels[:, start:], mask[:, start:]
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, labels.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    return (token_logp * mask).sum(-1), mask.sum(-1).float()


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-pair loss and the implicit rewards beta * log(pi / pi_ref)."""
    chosen_reward = beta * (policy_chosen - ref_chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_reward - rejected_reward)
    return loss, chosen_reward.detach(), rejected_reward.detach()
