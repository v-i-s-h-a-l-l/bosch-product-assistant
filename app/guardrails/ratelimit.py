"""In-memory rate limiting and a daily spend circuit breaker.

Single-process only; a multi-instance deployment would back these with Redis.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from app.config import RateLimits


class TokenBucket:
    def __init__(self, capacity: int, per_seconds: float):
        self.capacity = capacity
        self.rate = capacity / per_seconds
        self.tokens = float(capacity)
        self.updated = time.monotonic()

    def take(self) -> float:
        """Consume one token. Returns 0 if allowed, else seconds until a token is available."""
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) / self.rate


@dataclass
class Decision:
    allowed: bool
    reason: str = ""
    retry_after_s: int = 0


class RateLimiter:
    def __init__(self, limits: RateLimits):
        self.limits = limits
        self._lock = threading.Lock()
        self._session: dict[str, TokenBucket] = {}
        self._ip_minute: dict[str, TokenBucket] = {}
        self._ip_day: dict[str, tuple[date, int]] = {}
        self._calls = 0

    def _prune(self) -> None:
        """Drop state that no longer limits anything: a bucket idle for a full window has
        refilled (same as absent), and day counters from earlier days have reset."""
        now, today = time.monotonic(), date.today()
        for buckets in (self._session, self._ip_minute):
            for key in [k for k, b in buckets.items() if now - b.updated >= 60]:
                del buckets[key]
        for ip in [ip for ip, (day, _) in self._ip_day.items() if day != today]:
            del self._ip_day[ip]

    def check(self, session_id: str, ip: str) -> Decision:
        with self._lock:
            self._calls += 1
            if self._calls % 200 == 0:
                self._prune()
            day, count = self._ip_day.get(ip, (date.today(), 0))
            if day != date.today():
                day, count = date.today(), 0
            if count >= self.limits.ip_per_day:
                return Decision(False, "daily message limit reached", 3600)

            for key, buckets, capacity, reason in (
                (session_id, self._session, self.limits.session_per_minute, "too many messages in this chat"),
                (ip, self._ip_minute, self.limits.ip_per_minute, "too many messages from this network"),
            ):
                bucket = buckets.setdefault(key, TokenBucket(capacity, 60))
                wait = bucket.take()
                if wait:
                    return Decision(False, reason, max(1, round(wait)))

            self._ip_day[ip] = (day, count + 1)
            return Decision(True)


class BudgetGuard:
    """Hard spend caps (total and per day), persisted to disk so restarts don't reset them.

    The ledger file is shared by the server, CLI and eval runs. When a cap is reached the
    service stops calling the LLM and answers in degraded mode instead.
    """

    def __init__(self, daily_budget_usd: float, total_budget_usd: float, ledger_path: Path | None = None):
        self.daily_budget_usd = daily_budget_usd
        self.total_budget_usd = total_budget_usd
        self.ledger_path = ledger_path
        self._lock = threading.Lock()
        self._memory: dict = {"total_usd": 0.0, "by_day": {}}

    def _read(self) -> dict:
        if self.ledger_path and self.ledger_path.exists():
            try:
                return json.loads(self.ledger_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return self._memory

    def _write(self, data: dict) -> None:
        self._memory = data
        if self.ledger_path:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.ledger_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self.ledger_path)

    def record(self, cost_usd: float) -> None:
        if cost_usd <= 0:
            return
        with self._lock:
            data = self._read()
            today = date.today().isoformat()
            data["total_usd"] = round(data.get("total_usd", 0.0) + cost_usd, 6)
            data.setdefault("by_day", {})[today] = round(data["by_day"].get(today, 0.0) + cost_usd, 6)
            self._write(data)

    @property
    def spent_today(self) -> float:
        with self._lock:
            return self._read().get("by_day", {}).get(date.today().isoformat(), 0.0)

    @property
    def spent_total(self) -> float:
        with self._lock:
            return self._read().get("total_usd", 0.0)

    def exhausted(self) -> bool:
        return self.spent_total >= self.total_budget_usd or self.spent_today >= self.daily_budget_usd
