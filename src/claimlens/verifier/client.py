"""Async client for any OpenAI-compatible chat endpoint (Ollama, vLLM, ...).

The underlying AsyncOpenAI client is created inside each `complete_many` call and
closed at the end. Its HTTP connection pool is bound to the event loop it was
created in; reusing it across `asyncio.run()` calls fails with keep-alive servers.
"""

import asyncio
import time
from collections.abc import Callable
from typing import Any

from claimlens.verifier.prompt import PromptVariant, verdict_schema


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: str | None = "json_schema",
        extra_body: dict[str, Any] | None = None,
        concurrency: int = 4,
        timeout_s: float = 120.0,
        prompt_variant: PromptVariant = "zeroshot",
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self.concurrency = concurrency
        self.prompt_variant = prompt_variant
        self.response_format = self._response_format(response_format, prompt_variant)

    @staticmethod
    def _response_format(kind: str | None, variant: PromptVariant) -> dict | None:
        if kind == "json_schema":
            schema = verdict_schema(variant)
            return {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": schema, "strict": True},
            }
        if kind == "json_object":
            return {"type": "json_object"}
        return None

    async def _complete(self, client, messages: list[dict[str, str]]) -> tuple[str, float]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
        }
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format
        t0 = time.perf_counter()
        resp = await client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or "", time.perf_counter() - t0

    async def complete_many(
        self,
        batch: list[list[dict[str, str]]],
        on_result: Callable[[int, str, float], None],
    ) -> None:
        """Run all requests with bounded concurrency; on_result(index, text, latency)."""
        from openai import AsyncOpenAI

        sem = asyncio.Semaphore(self.concurrency)
        async with AsyncOpenAI(
            base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s
        ) as client:

            async def run(i: int, messages: list[dict[str, str]]) -> None:
                async with sem:
                    text, latency = await self._complete(client, messages)
                on_result(i, text, latency)

            await asyncio.gather(*(run(i, m) for i, m in enumerate(batch)))
