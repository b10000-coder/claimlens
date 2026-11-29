"""LoRA fine-tuning of the verifier with Unsloth (GPU only; runs on Kaggle).

Used both for short smoke tests and full runs; the config decides which.

Usage:
    python scripts/train_sft.py --config configs/training/smoke_qwen35_4b.yaml
"""

import json
import math
import time
from pathlib import Path
from typing import Annotated

import typer
import yaml

from claimlens.training.sft_data import mix_examples, prompt_and_completion, tokenize_example
from claimlens.verifier.evaluate import load_examples
from claimlens.verifier.parse import parse_verdict


def main(
    config: Annotated[Path, typer.Option(help="Training config YAML.")],
    data_dir: Path = Path("data/processed"),
    out_dir: Path = Path("outputs/training"),
    reports_dir: Path = Path("reports/training"),
) -> None:
    cfg = yaml.safe_load(config.read_text())
    run = cfg["run_name"]
    seed = cfg.get("seed", 42)
    chat_kwargs = cfg.get("chat_kwargs", {})

    # Unsloth must be imported before transformers to apply its patches.
    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001
    import torch
    from datasets import Dataset
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    # -- model ------------------------------------------------------------------
    m = cfg["model"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=m["name"],
        max_seq_length=m["max_seq_length"],
        load_in_4bit=m.get("load_in_4bit", False),
        load_in_16bit=m.get("load_in_16bit", False),
        dtype=None,  # auto: bfloat16 if supported, else float16 (T4)
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)  # multimodal models return a processor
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

    # -- data -------------------------------------------------------------------
    d = cfg["data"]
    groups = [load_examples(data_dir, g["name"], g["split"]) for g in d["train"]]
    full_size = sum(len(g) for g in groups)
    examples = mix_examples(groups, d.get("max_samples"), seed)
    rows = [tokenize_example(tok, ex, chat_kwargs, d["max_length"]) for ex in examples]
    skipped = sum(r is None for r in rows)
    rows = [r for r in rows if r is not None]
    lengths = sorted(len(r["input_ids"]) for r in rows)
    print(f"train rows: {len(rows)} (skipped {skipped} longer than {d['max_length']} tokens)")
    print(f"tokens per row: median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
    sample_prompt, sample_completion = prompt_and_completion(tok, examples[0], chat_kwargs)
    print("---- sample prompt tail ----\n" + sample_prompt[-300:])
    print("---- sample completion ----\n" + sample_completion)

    # -- train ------------------------------------------------------------------
    class Timer(TrainerCallback):
        def __init__(self) -> None:
            self.marks: list[tuple[int, float]] = []

        def on_step_end(self, args, state, control, **kwargs):
            self.marks.append((state.global_step, time.perf_counter()))

    t = cfg["train"]
    timer = Timer()
    args = TrainingArguments(
        output_dir=str(out_dir / run),
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"],
        warmup_steps=t.get("warmup_steps", 0),
        max_steps=t.get("max_steps", -1),
        num_train_epochs=t.get("num_train_epochs", 1),
        lr_scheduler_type=t.get("lr_scheduler_type", "linear"),
        optim=t.get("optim", "adamw_8bit"),
        weight_decay=t.get("weight_decay", 0.0),
        logging_steps=1,
        fp16=not bf16,
        bf16=bf16,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
        callbacks=[timer],
    )
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()

    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    k = max(1, min(5, len(losses) // 4))
    per_step = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
    half = timer.marks[len(timer.marks) // 2 :]  # skip warm-up / kernel compilation
    steady_sps = (
        (half[-1][0] - half[0][0]) * per_step / (half[-1][1] - half[0][1])
        if len(half) > 1
        else float("nan")
    )

    # -- quick generation check -----------------------------------------------------
    FastLanguageModel.for_inference(model)
    samples = []
    for spec in cfg.get("eval_samples", []):
        for ex in load_examples(data_dir, spec["name"], spec["split"], spec["n"], seed):
            prompt, _ = prompt_and_completion(tok, ex, chat_kwargs)
            inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
            text = tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            v = parse_verdict(text, len(ex.evidence))
            samples.append(
                {
                    "example_id": ex.example_id,
                    "gold": ex.label.value,
                    "pred": v.label.value if v.label else None,
                    "status": v.status,
                    "raw": text[:300],
                }
            )

    report = {
        "run": run,
        "model": m["name"],
        "model_dtype": str(getattr(model, "dtype", "unknown")),
        "amp": "bf16" if bf16 else "fp16",
        "load_in_4bit": m.get("load_in_4bit", False),
        "gpu": torch.cuda.get_device_name(0),
        "train_rows": len(rows),
        "skipped_too_long": skipped,
        "median_tokens": lengths[len(lengths) // 2],
        "steps": trainer.state.global_step,
        "loss_first": sum(losses[:k]) / k,
        "loss_last": sum(losses[-k:]) / k,
        "loss_has_nan": any(math.isnan(x) or math.isinf(x) for x in losses),
        "losses": losses,
        "runtime_s": result.metrics.get("train_runtime"),
        "steady_samples_per_s": steady_sps,
        "est_hours_per_epoch_full_data": full_size / steady_sps / 3600 if steady_sps else None,
        "full_data_rows": full_size,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "generation_samples": samples,
        "generation_parse_ok": (
            sum(s["status"] == "ok" for s in samples) / len(samples) if samples else None
        ),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{run}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("losses",)}, indent=2))

    if cfg.get("save_adapter"):
        adapter_dir = out_dir / run / "adapter"
        model.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)
        print(f"adapter saved to {adapter_dir}")

    if cfg.get("merge_to"):
        # LoRA weights folded into the base model, saved in 16-bit for vLLM.
        model.save_pretrained_merged(cfg["merge_to"], tokenizer, save_method="merged_16bit")
        print(f"merged model saved to {cfg['merge_to']}")


if __name__ == "__main__":
    typer.run(main)
