"""Training loop pieces for DPO on top of a (merged) SFT model with a fresh LoRA adapter.

The reference policy is the SFT model itself: log-probs are computed once, before
training, with the adapter disabled, and stored with each pair. GPU-agnostic so the
loop can be exercised on CPU with a tiny model in tests.
"""

import contextlib
from collections.abc import Sequence

import torch
from transformers import Trainer

from claimlens.training.dpo_data import collate_pairs
from claimlens.training.dpo_loss import completion_logps, dpo_loss


def _adapter_off(model):
    disable = getattr(model, "disable_adapter", None)
    return disable() if callable(disable) else contextlib.nullcontext()


@torch.no_grad()
def pair_logps(
    model, rows: Sequence[dict], pad_id: int, use_adapter: bool = True, amp_dtype=None
) -> list:
    """(chosen, rejected) summed completion log-probs for each row, one pair per forward.

    amp_dtype should match training's mixed precision, so that reference and policy
    log-probs are computed the same way (otherwise step 0 already shows a margin).
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    out = []
    adapter = contextlib.nullcontext() if use_adapter else _adapter_off(model)
    amp = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    with adapter, amp:
        for row in rows:
            batch = collate_pairs([row], pad_id)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            logp, _ = completion_logps(logits, batch["labels"].to(device))
            out.append((float(logp[0]), float(logp[1])))
    model.train(was_training)
    return out


def add_reference_logps(model, rows: list[dict], pad_id: int, amp_dtype=None) -> list[dict]:
    refs = pair_logps(model, rows, pad_id, use_adapter=False, amp_dtype=amp_dtype)
    return [r | {"ref_chosen": c, "ref_rejected": j} for r, (c, j) in zip(rows, refs, strict=True)]


def preference_accuracy(
    model, rows: Sequence[dict], pad_id: int, beta: float, amp_dtype=None
) -> dict:
    """Share of pairs where the policy prefers chosen over rejected more than the reference."""
    if not rows:
        return {}
    pol = pair_logps(model, rows, pad_id, amp_dtype=amp_dtype)
    margins = [
        beta * ((pc - r["ref_chosen"]) - (pr - r["ref_rejected"]))
        for (pc, pr), r in zip(pol, rows, strict=True)
    ]
    chosen_delta = [pc - r["ref_chosen"] for (pc, _), r in zip(pol, rows, strict=True)]
    return {
        "pairs": len(rows),
        "reward_accuracy": sum(m > 0 for m in margins) / len(rows),
        "mean_margin": sum(margins) / len(rows),
        "mean_chosen_logp_change": sum(chosen_delta) / len(rows),
    }


class DPOTrainer(Trainer):
    """transformers.Trainer with the DPO objective (+ optional NLL on the chosen answer)."""

    def __init__(self, *args, beta: float = 0.1, rpo_alpha: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        # compute_loss returns a per-batch mean and ignores num_items_in_batch, so the
        # Trainer must divide by the accumulation steps itself. Models whose forward takes
        # **kwargs (Qwen does) make it skip that division: a silent 16x larger update.
        self.model_accepts_loss_kwargs = False
        self.beta = beta
        self.rpo_alpha = rpo_alpha
        self.dpo_log: list[dict] = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        n = inputs["ref_chosen"].shape[0]
        logits = model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        ).logits
        logp, ntok = completion_logps(logits, inputs["labels"])
        loss, cr, rr = dpo_loss(
            logp[:n], logp[n:], inputs["ref_chosen"], inputs["ref_rejected"], self.beta
        )
        loss = loss.mean()
        if self.rpo_alpha:
            loss = loss + self.rpo_alpha * (-(logp[:n] / ntok[:n].clamp(min=1))).mean()
        self.dpo_log.append(
            {
                "loss": float(loss.detach()),
                "reward_accuracy": float((cr > rr).float().mean()),
                "margin": float((cr - rr).mean()),
            }
        )
        return (loss, {"logits": logits}) if return_outputs else loss
