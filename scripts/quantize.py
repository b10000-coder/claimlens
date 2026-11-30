"""Post-training quantization of the merged verifier with llm-compressor (data-free).

Schemes (compressed-tensors format, auto-detected by vLLM):
  W8A8  : int8 weights (per channel) + int8 activations (dynamic, per token). Turing (T4)
          has int8 tensor cores, so this is the scheme with a real chance to be faster.
  W4A16 : int4 weights (group 128), fp16 activations. Saves memory; T4 has no Marlin
          kernel, so speed depends on the fallback kernel.
Both are round-to-nearest (no calibration data). Layers whose shapes the kernels cannot
handle (e.g. the small Gated DeltaNet projections), the vision tower and lm_head stay fp16.

Usage (own venv: llm-compressor pins its own transformers):
    python scripts/quantize.py --model /tmp/sft-a-merged --out /tmp/sft-a-w8a8 --scheme W8A8
"""

import json
import shutil
import time
from pathlib import Path
from typing import Annotated

import typer

BASE_IGNORE = ["lm_head", "re:.*visual.*", "re:.*vision.*", "re:.*mtp.*"]
DIVISOR = {"W8A8": 16, "W4A16": 128}  # kernel-friendly input/output sizes per scheme


def shape_ignores(linears: list[tuple[str, int, int]], scheme: str) -> list[str]:
    """Exact names of Linear layers whose in/out sizes the quantized kernels cannot tile."""
    d = DIVISOR[scheme]
    return [name for name, n_in, n_out in linears if n_in % d or n_out % d]


def main(
    model: Annotated[Path, typer.Option(help="Merged fp16 model directory.")],
    out: Annotated[Path, typer.Option(help="Output directory.")],
    scheme: Annotated[str, typer.Option(help="W8A8 or W4A16.")] = "W8A8",
) -> None:
    import torch
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    if scheme not in DIVISOR:
        raise typer.BadParameter(f"scheme must be one of {list(DIVISOR)}")
    t0 = time.perf_counter()
    arch = (AutoConfig.from_pretrained(model).architectures or [""])[0]
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in arch else AutoModelForCausalLM
    m = cls.from_pretrained(model, torch_dtype=torch.float16, device_map="cuda")
    linears = [
        (n, mod.in_features, mod.out_features)
        for n, mod in m.named_modules()
        if isinstance(mod, torch.nn.Linear)
    ]
    ignore = BASE_IGNORE + shape_ignores(linears, scheme)
    print(
        f"{arch}: {len(linears)} Linear layers; {len(ignore) - len(BASE_IGNORE)} kept fp16 by shape"
    )

    oneshot(model=m, recipe=QuantizationModifier(targets="Linear", scheme=scheme, ignore=ignore))
    out.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out, save_compressed=True)
    AutoTokenizer.from_pretrained(model).save_pretrained(out)
    for f in model.iterdir():  # chat template, processor config, ... (anything not yet written)
        if f.is_file() and not (out / f.name).exists() and "safetensors" not in f.name:
            shutil.copy(f, out / f.name)
    info = {
        "scheme": scheme,
        "architecture": arch,
        "linear_layers": len(linears),
        "ignored_by_shape": shape_ignores(linears, scheme),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "quantization_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "ignored_by_shape"}))


if __name__ == "__main__":
    typer.run(main)
