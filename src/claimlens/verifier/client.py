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
        top_logprobs: int = 0,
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
        self.top_logprobs = top_logprobs  # >0: also return per-token top-k log-probs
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

    async def _complete(
        self, client, messages: list[dict[str, str]]
    ) -> tuple[str, float, list[tuple[str, dict[str, float]]] | None]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
        }
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format
        if self.top_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = self.top_logprobs
        t0 = time.perf_counter()
        resp = await client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        tokens = None
        if self.top_logprobs and choice.logprobs and choice.logprobs.content:
            tokens = [
                (t.token, {alt.token: alt.logprob for alt in (t.top_logprobs or [])})
                for t in choice.logprobs.content
            ]
        return choice.message.content or "", latency, tokens

    async def complete_many(
        self,
        batch: list[list[dict[str, str]]],
        on_result: Callable[[int, str, float], None],
        on_logprobs: Callable[[int, list], None] | None = None,
    ) -> None:
        """Run all requests with bounded concurrency; on_result(index, text, latency).

        With top_logprobs > 0, on_logprobs(index, tokens) also receives
        [(token, {alternative: logprob})] for every generated token.
        """
        from openai import AsyncOpenAI

        sem = asyncio.Semaphore(self.concurrency)
        async with AsyncOpenAI(
            base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s
        ) as client:

            async def run(i: int, messages: list[dict[str, str]]) -> None:
                async with sem:
                    text, latency, tokens = await self._complete(client, messages)
                if on_logprobs is not None and tokens is not None:
                    on_logprobs(i, tokens)
                on_result(i, text, latency)

            await asyncio.gather(*(run(i, m) for i, m in enumerate(batch)))
