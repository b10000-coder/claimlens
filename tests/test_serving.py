import importlib.util
from pathlib import Path

import pytest


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summarize_and_memory_parsing():
    bench = _load("bench_serving")
    r = bench.summarize([1.0, 2.0, 3.0, 4.0, 10.0], wall_s=5.0)
    assert r["p50_s"] == 3.0 and r["p99_s"] == 10.0 and r["requests_per_s"] == pytest.approx(1.0)
    log = "INFO Model loading took 8.47 GiB and 12.3 s\nINFO GPU KV cache size: 41,232 tokens"
    assert bench.memory_from_log(log) == {"weights_gib": 8.47, "kv_cache_tokens": 41232}


def test_shape_ignores_keep_untileable_layers_fp16():
    q = _load("quantize")
    linears = [("a.q_proj", 2560, 4096), ("a.linear_attn.in_proj_ba", 2560, 48), ("b", 2568, 128)]
    assert q.shape_ignores(linears, "W4A16") == ["a.linear_attn.in_proj_ba", "b"]
    assert q.shape_ignores(linears, "W8A8") == ["b"]
