from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

from .config import LLMSettings


@dataclass(slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    successful_requests: int = 0
    cost_usd: float = 0.0

    def snapshot(self) -> tuple[int, int, int, int, float]:
        return (
            self.input_tokens,
            self.output_tokens,
            self.requests,
            self.successful_requests,
            self.cost_usd,
        )


class OpenAIChatClient:
    """Small OpenAI-compatible async client with explicit, optional pricing.

    Model prices change over time, so this package never guesses them. Set
    ``*_cost_per_million`` in the run config when cost accounting is required.
    """

    __slots__ = ("_client", "_settings", "usage")

    def __init__(self, settings: LLMSettings, *, client: Any | None = None):
        self._settings = settings
        if client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:  # pragma: no cover - packaging failure path
                raise RuntimeError(
                    "openai is not installed; install the project dependencies"
                ) from exc
            kwargs: dict[str, Any] = {"api_key": settings.api_key()}
            if settings.base_url:
                kwargs["base_url"] = settings.base_url
            kwargs["max_retries"] = 0
            kwargs["timeout"] = settings.request_timeout_seconds
            client = AsyncOpenAI(**kwargs)
        self._client = client
        self.usage = TokenUsage()

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {
            "model": self._settings.model,
            "messages": messages,
            "temperature": self._settings.temperature,
        }
        if self._settings.max_tokens is not None:
            request["max_tokens"] = self._settings.max_tokens
        self.usage.requests += 1
        try:
            response = await asyncio.wait_for(
                self._client.chat.completions.create(**request),
                timeout=self._settings.request_timeout_seconds,
            )
        except asyncio.TimeoutError:
            raise RuntimeError("model request timed out") from None
        except Exception as exc:
            raise RuntimeError(
                f"model request failed ({type(exc).__name__})"
            ) from None
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        input_rate = self._settings.input_cost_per_million or 0.0
        output_rate = self._settings.output_cost_per_million or 0.0
        self.usage.input_tokens += input_tokens
        self.usage.output_tokens += output_tokens
        self.usage.cost_usd += (
            input_tokens * input_rate + output_tokens * output_rate
        ) / 1_000_000
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("model returned an empty text completion")
        self.usage.successful_requests += 1
        return content.strip()


SC_ENSEMBLE_PROMPT = """Several solutions have been generated for the following navigation problem:

{problem}

The candidate solutions are:

{solutions}

Carefully evaluate each candidate. Choose the one that is most likely to be correct.
Return only one JSON object with a solution_letter field containing A, B, C, etc.
"""


class WorkflowLLM:
    """Per-invocation, request-bounded LLM capability for generated code."""

    __slots__ = ("_calls", "_client", "_max_calls", "_max_prompt_chars")

    def __init__(
        self,
        client: Any,
        *,
        max_calls: int = 8,
        max_prompt_chars: int = 100_000,
    ):
        self._client = client
        self._calls = 0
        self._max_calls = max_calls
        self._max_prompt_chars = max_prompt_chars

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        if not isinstance(prompt, str) or (
            system is not None and not isinstance(system, str)
        ):
            raise TypeError("workflow LLM prompts must be strings")
        character_count = len(prompt) + len(system or "")
        if character_count > self._max_prompt_chars:
            raise ValueError(
                f"workflow LLM prompt exceeds {self._max_prompt_chars} characters"
            )
        if self._calls >= self._max_calls:
            raise RuntimeError(
                f"workflow LLM request budget exhausted ({self._max_calls} calls)"
            )
        self._calls += 1
        try:
            return await self._client.complete(prompt, system=system)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"workflow LLM request failed ({type(exc).__name__})"
            ) from None

    async def custom(self, input: str, instruction: str = "") -> str:
        return await self.complete(instruction + input)

    async def sc_ensemble(self, solutions: list[str], problem: str) -> str:
        if not 1 <= len(solutions) <= 26 or not all(
            isinstance(solution, str) for solution in solutions
        ):
            raise ValueError("sc_ensemble requires 1-26 string solutions")
        rendered = "\n\n".join(
            f"{chr(65 + index)}:\n{solution}"
            for index, solution in enumerate(solutions)
        )
        response = await self.complete(
            SC_ENSEMBLE_PROMPT.format(problem=problem, solutions=rendered)
        )
        try:
            letter = str(json.loads(response).get("solution_letter") or "").upper()
        except (AttributeError, json.JSONDecodeError):
            match = re.search(r"\b([A-Z])\b", response.upper())
            letter = "" if match is None else match.group(1)
        index = ord(letter[:1]) - 65 if letter else -1
        return solutions[index] if 0 <= index < len(solutions) else solutions[0]
