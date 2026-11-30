"""Record/replay cache for LLM calls (opt-in: LLM_CACHE=true or `eval --cache`).

The key is a hash of the exact request (model, messages, tools, tool_choice, schema), so a
replay only happens when the conversation is byte-identical. Replayed calls cost $0 and are
marked `cache:<model>` in traces. Used for re-running evals after harness/report changes and
for rehearsing the demo; it is off by default so live questions always hit the model.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from app.agent.llm_client import ChatModel, LLMResponse, ToolCall
from app.config import DATA_DIR
from app.observability.tracing import Usage

CACHE_DIR = DATA_DIR / "llm_cache"


class CachingChatModel:
    def __init__(self, inner: ChatModel, model_name: str, directory: Path = CACHE_DIR):
        self.inner = inner
        self.model_name = model_name
        self.directory = directory

    def complete(self, messages: list[dict], tools: list[dict], tool_choice: str,
                 response_format: dict | None, timeout_s: float) -> LLMResponse:
        key = hashlib.sha256(json.dumps(
            [self.model_name, messages, tools, tool_choice, response_format],
            sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        path = self.directory / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(data["content"], [ToolCall(**c) for c in data["tool_calls"]],
                               Usage(), f"cache:{data['model']}")
        response = self.inner.complete(messages, tools, tool_choice, response_format, timeout_s)
        if response.truncated:
            return response  # don't replay failures
        self.directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "content": response.content,
            "tool_calls": [asdict(c) for c in response.tool_calls],
            "model": response.model,
        }, ensure_ascii=False), encoding="utf-8")
        return response
