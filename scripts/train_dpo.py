"""DPO on top of the SFT model (GPU only; runs on Kaggle).

Loads the merged SFT model, adds a fresh LoRA adapter (so the reference policy is the
SFT model with the adapter disabled), trains on resources/dpo/pairs.jsonl and merges
the result for vLLM. ~10% of claims are held out to check that the preference
generalises beyond the training pairs.

Usage:
    python scripts/train_dpo.py --config configs/training/dpo_a_qwen35_4b.yaml
"""

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
import yaml

from claimlens.training.dpo_data import assign_fold, collate_pairs, tokenize_pair


def main(
    config: Annotated[Path, typer.Option(help="DPO config YAML.")],
    out_dir: Path = Path("outputs/training"),
    reports_dir: Path = Path("reports/training"),
) -> None:
    cfg = yaml.safe_load(config.read_text())
    run, seed = cfg["run_name"], cfg.get("seed", 42)
    chat_kwargs = cfg.get("chat_kwargs", {})
    d, o, t = cfg["data"], cfg["dpo"], cfg["train"]

    os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")  # the DPO loss needs real logits
    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001
    import torch
    from datasets import Dataset
    from transformers import TrainingArguments

    from claimlens.training.dpo_trainer import (
        DPOTrainer,
        add_reference_logps,
        preference_accuracy,
    )

    # -- model: merged SFT + fresh LoRA ---------------------------------------------
    m = cfg["model"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=m["name"],
        max_seq_length=m["max_seq_length"],
        load_in_4bit=m.get("load_in_4bit", False),
        load_in_16bit=m.get("load_in_16bit", False),
        dtype=None,
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = FastLanguageModel.get_peft_model(
        model,
        **cfg["lora"],
        use_gradient_checkpointing="unsloth",
        random_state=seed,
        max_seq_length=m["max_seq_length"],
    )
    bf16 = is_bfloat16_supported()
    amp_dtype = torch.bfloat16 if bf16 else torch.float16

    # -- pairs: tokenise, hold out claims, reference log-probs -------------------------
    pairs = [json.loads(line) for line in Path(d["pairs"]).read_text().splitlines() if line]
    random.Random(seed).shuffle(pairs)
    k = round(1 / d["val_fraction"])
    val_pairs = [p for p in pairs if assign_fold(p["example"]["claim"], k) == 0]
    train_pairs = [p for p in pairs if assign_fold(p["example"]["claim"], k) != 0]

    def rows_of(ps):
        rows = [tokenize_pair(tok, p, chat_kwargs, d["max_length"]) for p in ps]
        return [r for r in rows if r is not None]

    train_rows, val_rows = rows_of(train_pairs), rows_of(val_pairs)
    print(f"pairs: {len(train_rows)} train, {len(val_rows)} held-out claims")
    print("errors:", Counter(r["error"] for r in train_rows).most_common())

    t0 = time.perf_counter()
    train_rows = add_reference_logps(model, train_rows, tok.pad_token_id, amp_dtype)
    val_rows = add_reference_logps(model, val_rows, tok.pad_token_id, amp_dtype)
    ref_s = time.perf_counter() - t0
    print(f"reference log-probs in {ref_s:.0f}s")

    # -- train --------------------------------------------------------------------------
    args = TrainingArguments(
        output_dir=str(out_dir / run),
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"],
        warmup_steps=t.get("warmup_steps", 0),
        num_train_epochs=t.get("num_train_epochs", 1),
        max_steps=t.get("max_steps", -1),
        lr_scheduler_type=t.get("lr_scheduler_type", "linear"),
        optim=t.get("optim", "adamw_8bit"),
        logging_steps=1,
        fp16=not bf16,
        bf16=bf16,
        save_strategy="no",
        report_to="none",
        seed=seed,
        remove_unused_columns=False,
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        data_collator=lambda batch: collate_pairs(batch, tok.pad_token_id),
        beta=o["beta"],
        rpo_alpha=o.get("rpo_alpha", 0.0),
    )
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()

    log = trainer.dpo_log
    n = max(1, len(log) // 10)

    def avg(rows, key):
        return sum(r[key] for r in rows) / len(rows) if rows else None

    report = {
        "run": run,
        "base_model": m["name"],
        "beta": o["beta"],
        "rpo_alpha": o.get("rpo_alpha", 0.0),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "errors_train": dict(Counter(r["error"] for r in train_rows)),
        "steps": trainer.state.global_step,
        "first_10pct": {k: avg(log[:n], k) for k in ("loss", "reward_accuracy", "margin")},
        "last_10pct": {k: avg(log[-n:], k) for k in ("loss", "reward_accuracy", "margin")},
        "val_after": preference_accuracy(model, val_rows, tok.pad_token_id, o["beta"], amp_dtype),
        "reference_logps_s": ref_s,
        "runtime_s": result.metrics.get("train_runtime"),
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "dpo_log": log,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{run}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dpo_log"}, indent=2))

    if cfg.get("save_adapter"):
        adapter_dir = out_dir / run / "adapter"
        model.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)
        print(f"adapter saved to {adapter_dir}")
    if cfg.get("merge_to"):
        model.save_pretrained_merged(cfg["merge_to"], tokenizer, save_method="merged_16bit")
        print(f"merged model saved to {cfg['merge_to']}")


if __name__ == "__main__":
    typer.run(main)
