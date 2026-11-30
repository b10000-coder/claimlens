"""Build supervised fine-tuning examples for the verifier.

The prompt is rendered with the model's own chat template and the same options used
at inference time (thinking disabled), so training and serving see identical text.
Loss is computed on the assistant answer only.
"""

import json
import random
from collections.abc import Sequence
from typing import Any

from claimlens.data.schema import Label, VerificationExample
from claimlens.verifier.prompt import build_messages

PROMPT_VARIANT = "sft"  # rationale + label; see claimlens.verifier.prompt


def target_rationale(ex: VerificationExample) -> list[int]:
    if ex.label == Label.NEI:
        return []
    if ex.rationale_ids is not None:
        return ex.rationale_ids
    return list(range(len(ex.evidence)))  # HealthVer: the whole passage is the evidence


def target_json(ex: VerificationExample) -> str:
    """Answer in the exact key order of the `sft` inference schema."""
    return json.dumps({"rationale": target_rationale(ex), "label": ex.label.value})


def mix_examples(
    groups: Sequence[Sequence[VerificationExample]], max_samples: int | None, seed: int
) -> list[VerificationExample]:
    pool = [ex for group in groups for ex in group]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:max_samples] if max_samples else pool


def prompt_and_completion(
    tokenizer: Any,
    ex: VerificationExample,
    chat_kwargs: dict[str, Any],
    answer: str | None = None,
) -> tuple[str, str]:
    """Render (prompt, completion) strings with the model's chat template.

    The completion is taken as the suffix of the full conversation after the
    generation prompt, so it ends with the template's own end-of-turn tokens.
    `answer` defaults to the gold target (DPO passes the rejected answer too).
    """
    messages = build_messages(ex.claim, ex.evidence, PROMPT_VARIANT)
    answer = target_json(ex) if answer is None else answer
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **chat_kwargs
    )
    full = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=False,
        **chat_kwargs,
    )
    if full.startswith(prompt) and answer in full[len(prompt) :]:
        return prompt, full[len(prompt) :]
    # Some templates render history differently from the generation prompt.
    return prompt, answer + (tokenizer.eos_token or "")


def tokenize_example(
    tokenizer: Any,
    ex: VerificationExample,
    chat_kwargs: dict[str, Any],
    max_length: int,
    answer: str | None = None,
) -> dict[str, list[int]] | None:
    """input_ids / attention_mask / labels with the prompt masked out (-100).

    Returns None if the example does not fit: truncating would cut the answer.
    """
    prompt, completion = prompt_and_completion(tokenizer, ex, chat_kwargs, answer)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_length:
        return None
    input_ids = p_ids + c_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(p_ids) + c_ids,
    }
