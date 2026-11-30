"""Structured per-turn traces, written as JSON lines to logs/ (one file per day).

By default only metrics are written: no message text, reply text or tool arguments, because
nothing about the user is kept beyond the session. LOG_MESSAGE_TEXT=true keeps the (PII-redacted)
text for debugging.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import LOG_DIR


@dataclass
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def __iadd__(self, other: Usage) -> Usage:
        self.input_tokens += other.input_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.output_tokens += other.output_tokens
        return self


def estimate_cost(usage: Usage, input_per_m: float, cached_per_m: float, output_per_m: float) -> float:
    uncached = max(0, usage.input_tokens - usage.cached_input_tokens)
    return (uncached * input_per_m + usage.cached_input_tokens * cached_per_m
            + usage.output_tokens * output_per_m) / 1_000_000


@dataclass
class ToolTrace:
    name: str
    arguments: dict[str, Any]
    duration_ms: float
    output_preview: str
    error: str | None = None


@dataclass
class TurnTrace:
    session_id: str
    turn: int
    user_text: str
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    input_flags: list[str] = field(default_factory=list)
    pii_redacted: list[str] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)
    llm_calls: int = 0
    tools: list[ToolTrace] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    validator_violations: list[str] = field(default_factory=list)
    repaired: bool = False
    fallback: str | None = None
    response_type: str | None = None
    answer_preview: str = ""
    latency_ms: float = 0.0
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def finish(self) -> None:
        self.latency_ms = round((time.perf_counter() - self._t0) * 1000, 1)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("_t0", None)
        return data


def without_text(data: dict[str, Any]) -> dict[str, Any]:
    """Drop everything that can carry what the user typed or was told."""
    for key in ("user_text", "answer_preview"):
        data.pop(key, None)
    data["tools"] = [{k: t[k] for k in ("name", "duration_ms")} | {"error": bool(t["error"])}
                     for t in data["tools"]]
    data["validator_violations"] = [v.split(":", 1)[0] for v in data["validator_violations"]]
    return data


class TraceWriter:
    def __init__(self, directory: Path = LOG_DIR, include_text: bool = False):
        self.directory = directory
        self.include_text = include_text
        self._lock = threading.Lock()

    def write(self, trace: TurnTrace) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"traces-{datetime.now().strftime('%Y%m%d')}.jsonl"
        data = trace.to_dict()
        if not self.include_text:
            data = without_text(data)
        line = json.dumps(data, ensure_ascii=False)
        with self._lock, path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
