# ClaimLens

[![ci](https://github.com/b10000-coder/claimlens/actions/workflows/ci.yml/badge.svg)](https://github.com/b10000-coder/claimlens/actions/workflows/ci.yml)

> 🚧 Work in progress — see [ROADMAP.md](ROADMAP.md) for current status.

Evidence-grounded verification of medical claims and LLM answers.

Given a health claim (or a full LLM answer), ClaimLens retrieves scientific evidence, decides per claim whether it is **supported**, **refuted**, **conflicting** or has **insufficient evidence**, and returns rationale sentences and a calibrated confidence score. Low-confidence cases are routed to human review.

## Highlights (planned)

- **Fine-tuned verifier** — QLoRA SFT + DPO on HealthVer / SciFact, bilingual (English + Turkish)
- **Hybrid, hierarchical retrieval** — BM25 + dense + reranker; abstract → sentence
- **Multi-agent pipeline** — per-source verdicts, conflict detection, consensus (LangGraph)
- **Calibrated abstention** — ECE, selective prediction, human-review queue
- **Self-hosted inference** — vLLM, fp16 vs 4-bit AWQ, P50/P95 latency

## Intended use

Research and engineering demonstration. **Not a medical device** and not intended for diagnosis or treatment decisions.

## Development

```bash
uv sync
uv run pytest
```
