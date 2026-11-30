# Translate-test: TR claim -> EN -> English-only model

Translator: `translategemma:12b` via Ollama on a MacBook M1 (16 GB), one request at a
time. 311 claims translated back to English.

| added latency per claim | seconds |
|---|---|
| mean | 6.87 |
| p50 | 6.17 |
| p95 | 13.37 |

Laptop CPU/GPU timing: it shows that translate-test adds a second model call per
claim, not what that call would cost on a served GPU.
