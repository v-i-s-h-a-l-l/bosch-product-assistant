"""Scripted stand-in for the LLM, so the loop can be tested without an API key."""

from __future__ import annotations

import json
from itertools import count

from app.agent.llm_client import LLMResponse, LLMUnavailable, ToolCall
from app.observability.tracing import Usage

_ids = count(1)


def tool_call(name: str, **arguments) -> LLMResponse:
    return LLMResponse(None, [ToolCall(f"call_{next(_ids)}", name, json.dumps(arguments))],
                       Usage(1000, 0, 50), "fake-model")


def final(message: str, type_: str = "answer", products=(), suggested=()) -> LLMResponse:
    body = {"type": type_, "message": message, "products": list(products), "suggested_replies": list(suggested)}
    return LLMResponse(json.dumps(body), [], Usage(1200, 800, 120), "fake-model")


class ScriptedLLM:
    def __init__(self, *responses: LLMResponse):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, tools, tool_choice, response_format, timeout_s):
        self.calls.append({"messages": messages, "tool_choice": tool_choice})
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)


class DownLLM:
    def complete(self, *args, **kwargs):
        raise LLMUnavailable("simulated outage")
