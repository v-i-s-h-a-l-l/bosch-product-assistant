"""LLM access behind a small interface, with the resilience a public website needs.

- Timeouts: connect / request, capped by the turn's remaining deadline.
- Retries: exponential backoff + jitter on 429 / 5xx / timeouts, honouring Retry-After.
- Circuit breaker per model, then the configured fallback model.
- Concurrency cap across all sessions.
- Provider compatibility: parameters a provider rejects (reasoning_effort, json_schema, ...)
  are downgraded once and remembered, so OpenAI-compatible providers can be swapped in.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import openai

from app.config import LLMSettings
from app.observability.tracing import Usage

log = logging.getLogger(__name__)

_RETRYABLE = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
              openai.InternalServerError)


class LLMError(Exception):
    """Base class for LLM failures."""


class LLMUnavailable(LLMError):
    """All models failed or are circuit-broken: callers should use degraded mode."""


class LLMConfigError(LLMError):
    """Non-retryable configuration problem (missing/invalid key, bad request)."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall]
    usage: Usage
    model: str
    truncated: bool = False   # hit the output-token cap


class ChatModel(Protocol):
    def complete(self, messages: list[dict], tools: list[dict], tool_choice: str,
                 response_format: dict | None, timeout_s: float) -> LLMResponse: ...


@dataclass
class CircuitBreaker:
    threshold: int = 5
    window_s: float = 60.0
    cooldown_s: float = 30.0
    failures: deque = field(default_factory=deque)
    open_until: float = 0.0

    def is_open(self) -> bool:
        return time.monotonic() < self.open_until

    def record_failure(self) -> None:
        now = time.monotonic()
        self.failures.append(now)
        while self.failures and now - self.failures[0] > self.window_s:
            self.failures.popleft()
        if len(self.failures) >= self.threshold:
            self.open_until = now + self.cooldown_s
            self.failures.clear()
            log.warning("Circuit opened for %.0fs", self.cooldown_s)

    def record_success(self) -> None:
        self.failures.clear()


@dataclass
class _ModelCompat:
    reasoning: str = "configured"          # configured -> none -> omit
    max_tokens_param: str = "max_completion_tokens"
    response_format: str = "json_schema"   # json_schema -> json_object -> none


class OpenAIChatModel:
    def __init__(self, settings: LLMSettings, max_concurrency: int = 16):
        if not settings.api_key:
            raise LLMConfigError("OPENAI_API_KEY is not set.")
        self.settings = settings
        self._client = openai.OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=httpx.Timeout(settings.request_timeout_s, connect=settings.connect_timeout_s),
            max_retries=0,  # retries are handled here, with jitter and deadline awareness
        )
        self.models = [m for m in (settings.model, settings.fallback_model) if m]
        self._breakers = {m: CircuitBreaker() for m in self.models}
        self._compat = {m: _ModelCompat() for m in self.models}
        self._semaphore = threading.BoundedSemaphore(max_concurrency)

    def complete(self, messages: list[dict], tools: list[dict], tool_choice: str,
                 response_format: dict | None, timeout_s: float) -> LLMResponse:
        deadline = time.monotonic() + timeout_s
        last_error: Exception | None = None
        for model in self.models:
            breaker = self._breakers[model]
            if breaker.is_open():
                continue
            attempt = 0
            while attempt <= self.settings.max_retries:
                remaining = deadline - time.monotonic()
                if remaining < 1:
                    raise LLMUnavailable("Turn deadline exceeded") from last_error
                try:
                    with self._semaphore:
                        response = self._call(model, messages, tools, tool_choice, response_format,
                                              min(remaining, self.settings.request_timeout_s))
                    breaker.record_success()
                    return response
                except _RETRYABLE as exc:
                    last_error = exc
                    breaker.record_failure()
                    attempt += 1
                    log.warning("LLM %s retryable error (%s), attempt %d", model, type(exc).__name__, attempt)
                    if attempt <= self.settings.max_retries:
                        time.sleep(min(_backoff(attempt, exc), max(0.0, deadline - time.monotonic() - 1)))
                except openai.BadRequestError as exc:
                    if self._downgrade(model, str(exc)):
                        continue  # retry immediately with compatible parameters
                    raise LLMConfigError(f"Bad request to {model}: {exc}") from exc
                except openai.NotFoundError as exc:
                    log.error("Model %s not found; trying fallback", model)
                    last_error = exc
                    break
                except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                    raise LLMConfigError(f"LLM authentication failed: {exc}") from exc
        raise LLMUnavailable("All LLM models failed or are unavailable") from last_error

    def _call(self, model: str, messages: list[dict], tools: list[dict], tool_choice: str,
              response_format: dict | None, timeout_s: float) -> LLMResponse:
        compat = self._compat[model]
        params: dict[str, Any] = {
            "model": model,
            "messages": messages,
            compat.max_tokens_param: self.settings.max_output_tokens,
            "timeout": timeout_s,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice
        if self.settings.reasoning_effort and compat.reasoning != "omit":
            params["reasoning_effort"] = ("none" if compat.reasoning == "none"
                                          else self.settings.reasoning_effort)
        if response_format and compat.response_format == "json_schema":
            params["response_format"] = {"type": "json_schema", "json_schema": response_format}
        elif response_format and compat.response_format == "json_object":
            params["response_format"] = {"type": "json_object"}

        completion = self._client.chat.completions.create(**params)
        message = completion.choices[0].message
        usage = completion.usage
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return LLMResponse(
            content=message.content,
            tool_calls=[ToolCall(tc.id, tc.function.name, tc.function.arguments)
                        for tc in (message.tool_calls or [])],
            usage=Usage(usage.prompt_tokens if usage else 0, cached, usage.completion_tokens if usage else 0),
            model=completion.model or model,
            truncated=completion.choices[0].finish_reason == "length",
        )

    def _downgrade(self, model: str, error: str) -> bool:
        compat, text = self._compat[model], error.lower()
        if "reasoning_effort" in text and compat.reasoning != "omit":
            # Some models only allow function tools with reasoning_effort='none' on Chat
            # Completions; omitting the parameter would apply their default and fail again.
            wants_none = "'none'" in text and compat.reasoning == "configured"
            compat.reasoning = "none" if wants_none else "omit"
        elif "max_completion_tokens" in text and compat.max_tokens_param != "max_tokens":
            compat.max_tokens_param = "max_tokens"
        elif ("json_schema" in text or "response_format" in text) and compat.response_format == "json_schema":
            compat.response_format = "json_object"
        elif ("json_object" in text or "response_format" in text) and compat.response_format == "json_object":
            compat.response_format = "none"
        else:
            return False
        log.warning("Downgraded request parameters for %s after: %s", model, error[:160])
        return True


def _backoff(attempt: int, exc: Exception) -> float:
    retry_after = None
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            retry_after = float(response.headers.get("retry-after", ""))
        except (TypeError, ValueError):
            retry_after = None
    if retry_after is not None and retry_after <= 8:
        return retry_after
    return 0.5 * (2 ** (attempt - 1)) + random.uniform(0, 0.25)
