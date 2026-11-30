"""Application settings, read once from environment variables (and `.env`)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "logs"


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _float(name: str, default: float) -> float:
    raw = _str(name)
    return float(raw) if raw else default


def _int(name: str, default: int) -> int:
    raw = _str(name)
    return int(raw) if raw else default


def _bool(name: str, default: bool) -> bool:
    raw = _str(name).lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str | None
    model: str
    fallback_model: str | None
    reasoning_effort: str | None
    max_output_tokens: int
    connect_timeout_s: float
    request_timeout_s: float
    max_retries: int
    price_input_per_m: float
    price_cached_input_per_m: float
    price_output_per_m: float


@dataclass(frozen=True)
class AgentLimits:
    max_rounds: int = 4               # LLM calls per user turn (incl. the final answer)
    max_tool_calls: int = 5           # tool executions per user turn
    turn_deadline_s: float = 25.0     # wall-clock budget for one user turn
    max_history_turns: int = 20       # user turns kept per session
    max_message_chars: int = 1500     # longer user input is truncated
    tool_result_max_chars: int = 7000 # ~1.75k tokens; fits a 10-family search without halving it


@dataclass(frozen=True)
class RateLimits:
    session_per_minute: int = 8
    ip_per_minute: int = 30
    ip_per_day: int = 300
    max_concurrent_llm_calls: int = 16
    daily_budget_usd: float = 2.0
    total_budget_usd: float = 4.0     # lifetime cap across all runs (logs/spend.json)


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings
    agent: AgentLimits = field(default_factory=AgentLimits)
    rate: RateLimits = field(default_factory=RateLimits)
    csv_path: Path = DATA_DIR / "bosch_product_catalog_mock.csv"
    db_path: Path = DATA_DIR / "catalog.db"
    llm_cache: bool = False           # record/replay LLM responses (evals, demo rehearsal)
    spend_ledger_path: Path = LOG_DIR / "spend.json"
    moderation_enabled: bool = True
    log_message_text: bool = False    # keep message/reply text in traces (debugging only)
    expose_debug: bool = False        # send tool/cost debug data and API docs to clients
    access_password: str = ""         # if set, the site asks for it (protects the API budget)
    embeddings_enabled: bool = False
    embedding_model: str = "text-embedding-3-small"
    support_url: str = "https://www.boschtools.com/us/en/service/contact-us (placeholder)"
    session_ttl_s: int = 1800
    today_override: str | None = None

    @property
    def today(self) -> date:
        """'Today' for staleness checks; can be frozen via TODAY for reproducible evals."""
        return date.fromisoformat(self.today_override) if self.today_override else date.today()


def load_settings() -> Settings:
    load_dotenv(ROOT_DIR / ".env")
    llm = LLMSettings(
        api_key=_str("OPENAI_API_KEY"),
        base_url=_str("LLM_BASE_URL") or None,
        model=_str("LLM_MODEL", "gpt-6.1-terra"),
        fallback_model=_str("LLM_FALLBACK_MODEL") or None,
        reasoning_effort=_str("LLM_REASONING_EFFORT", "low") or None,
        max_output_tokens=_int("LLM_MAX_OUTPUT_TOKENS", 1500),
        connect_timeout_s=_float("LLM_CONNECT_TIMEOUT_S", 3.0),
        request_timeout_s=_float("LLM_REQUEST_TIMEOUT_S", 15.0),
        max_retries=_int("LLM_MAX_RETRIES", 2),
        price_input_per_m=_float("PRICE_INPUT_PER_M", 1.0),
        price_cached_input_per_m=_float("PRICE_CACHED_INPUT_PER_M", 0.05),
        price_output_per_m=_float("PRICE_OUTPUT_PER_M", 5.0),
    )
    return Settings(
        llm=llm,
        rate=RateLimits(daily_budget_usd=_float("DAILY_BUDGET_USD", 2.0),
                        total_budget_usd=_float("TOTAL_BUDGET_USD", 4.0)),
        llm_cache=_bool("LLM_CACHE", False),
        moderation_enabled=_bool("MODERATION_ENABLED", True),
        log_message_text=_bool("LOG_MESSAGE_TEXT", False),
        expose_debug=_bool("EXPOSE_DEBUG", False),
        access_password=_str("ACCESS_PASSWORD"),
        embeddings_enabled=_bool("EMBEDDINGS_ENABLED", False),
        embedding_model=_str("EMBEDDING_MODEL", "text-embedding-3-small"),
        today_override=_str("TODAY") or None,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
