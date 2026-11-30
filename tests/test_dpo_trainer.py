"""End-to-end DPO loop on CPU with a tiny randomly initialised GPT-2 and a LoRA adapter."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
datasets = pytest.importorskip("datasets")


def _row(prompt, chosen, rejected):
    p = list(prompt)
    return {
        "chosen_input_ids": p + chosen,
        "chosen_labels": [-100] * len(p) + chosen,
        "rejected_input_ids": p + rejected,
        "rejected_labels": [-100] * len(p) + rejected,
        "error": "NEI->SUPPORTS",
    }


def test_dpo_loop_increases_preference_for_chosen(tmp_path):
    from claimlens.training.dpo_data import collate_pairs
    from claimlens.training.dpo_trainer import (
        DPOTrainer,
        add_reference_logps,
        preference_accuracy,
    )

    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=32, n_positions=32, n_embd=32, n_layer=2, n_head=2)
    model = transformers.GPT2LMHeadModel(cfg)
    model = peft.get_peft_model(
        model, peft.LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"], fan_in_fan_out=True)
    )
    rows = [_row([1, 2, 3, i % 5 + 4], [10, 11], [20, 21]) for i in range(16)]
    rows = add_reference_logps(model, rows, pad_id=0)
    before = preference_accuracy(model, rows, pad_id=0, beta=0.1)
    assert before["mean_margin"] == pytest.approx(0.0, abs=1e-5)  # fresh LoRA == reference

    args = transformers.TrainingArguments(
        output_dir=str(tmp_path),
        per_device_train_batch_size=2,
        learning_rate=5e-3,
        num_train_epochs=5,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        use_cpu=True,
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=datasets.Dataset.from_list(rows),
        data_collator=lambda b: collate_pairs(b, pad_id=0),
        beta=0.1,
        rpo_alpha=0.5,
    )
    trainer.train()
    after = preference_accuracy(model, rows, pad_id=0, beta=0.1)
    assert after["reward_accuracy"] == 1.0 and after["mean_margin"] > 0
    assert trainer.dpo_log and trainer.dpo_log[-1]["loss"] < trainer.dpo_log[0]["loss"]


def test_loss_is_divided_by_gradient_accumulation(tmp_path):
    """One step with GA=4 x batch 1 must equal one step with GA=1 x batch 4 (same data)."""
    from claimlens.training.dpo_data import collate_pairs
    from claimlens.training.dpo_trainer import DPOTrainer, add_reference_logps

    def run(bs, ga):
        torch.manual_seed(0)
        cfg = transformers.GPT2Config(
            vocab_size=32,
            n_positions=32,
            n_embd=32,
            n_layer=1,
            n_head=2,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
        model = peft.get_peft_model(
            transformers.GPT2LMHeadModel(cfg),
            peft.LoraConfig(
                r=4, target_modules=["c_attn"], fan_in_fan_out=True, init_lora_weights=False
            ),
        )
        rows = add_reference_logps(model, [_row([1, 2, 3], [10, 11], [20, 21])] * 4, pad_id=0)
        args = transformers.TrainingArguments(
            output_dir=str(tmp_path / f"{bs}-{ga}"),
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=ga,
            learning_rate=1e-2,
            max_steps=1,
            optim="sgd",
            save_strategy="no",
            report_to="none",
            remove_unused_columns=False,
            use_cpu=True,
        )
        DPOTrainer(
            model=model,
            args=args,
            train_dataset=datasets.Dataset.from_list(rows),
            data_collator=lambda b: collate_pairs(b, pad_id=0),
        ).train()
        return torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])

    assert torch.allclose(run(4, 1), run(1, 4), atol=1e-5)
