"""Merge a saved LoRA adapter into its base model (16-bit) so vLLM can serve it.

Usage (training venv, GPU):
    python scripts/merge_adapter.py --adapter path/to/adapter --out /tmp/merged
"""

from pathlib import Path
from typing import Annotated

import typer


def main(
    adapter: Annotated[Path, typer.Option(help="Directory with adapter_config.json.")],
    out: Annotated[Path, typer.Option(help="Where to write the merged model.")],
    max_seq_length: int = 1024,
) -> None:
    from unsloth import FastLanguageModel

    if not (adapter / "adapter_config.json").exists():
        raise typer.BadParameter(f"no adapter_config.json in {adapter}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter),
        max_seq_length=max_seq_length,
        load_in_4bit=False,
        load_in_16bit=True,
    )
    model.save_pretrained_merged(str(out), tokenizer, save_method="merged_16bit")
    print(f"merged model saved to {out}")


if __name__ == "__main__":
    typer.run(main)
