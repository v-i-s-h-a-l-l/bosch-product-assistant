"""ChatService: the single entry point used by the web API, the CLI and the eval harness.

Pipeline per message: rate limit -> sanitise -> PII redaction -> content moderation -> agent
(or degraded mode) -> product cards from the DB -> trace.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import openai

from app.agent.degraded import degraded_reply
from app.agent.llm_client import ChatModel, LLMConfigError, LLMError, OpenAIChatModel
from app.agent.loop import Agent, EventSink, Reply
from app.agent.state import SessionStore
from app.catalog.repository import Catalog
from app.catalog.search import Retriever
from app.config import Settings, get_settings
from app.guardrails.input import sanitize
from app.guardrails.moderation import Moderator, OpenAIModerator
from app.guardrails.pii import redact
from app.guardrails.ratelimit import BudgetGuard, RateLimiter
from app.observability.tracing import TraceWriter, TurnTrace
from app.tools.context import ToolContext
from app.tools.views import card

log = logging.getLogger(__name__)


@dataclass
class ChatResponse:
    session_id: str
    type: str
    message: str
    products: list[dict[str, Any]] = field(default_factory=list)
    suggested_replies: list[str] = field(default_factory=list)
    mode: str = "agent"                       # agent | degraded | guardrail
    retry_after_s: int | None = None
    session_expired: bool = False             # the client's old chat was gone; this one is new
    debug: dict[str, Any] = field(default_factory=dict)


class ChatService:
    def __init__(self, settings: Settings | None = None, llm: ChatModel | None = None,
                 catalog: Catalog | None = None, trace_writer: TraceWriter | None = None,
                 moderator: Moderator | None = None):
        self.settings = settings or get_settings()
        self.catalog = catalog or Catalog.load(self.settings.db_path)
        self.tool_ctx = ToolContext(self.catalog, Retriever(self.catalog, self._embeddings()), self.settings.today)
        self.sessions = SessionStore(self.settings.session_ttl_s)
        self.rate_limiter = RateLimiter(self.settings.rate)
        self.budget = BudgetGuard(self.settings.rate.daily_budget_usd, self.settings.rate.total_budget_usd,
                                  self.settings.spend_ledger_path)
        self.traces = trace_writer or TraceWriter(include_text=self.settings.log_message_text)
        self.llm = llm if llm is not None else self._default_llm()
        # Injected (test) LLMs get no network moderator unless one is injected too.
        self.moderator = moderator or (self._default_moderator() if llm is None else None)
        self.agent = Agent(self.llm, self.tool_ctx, self.settings) if self.llm else None

    def _embeddings(self):
        """Semantic index if enabled and built; otherwise None (BM25-only search)."""
        if not (self.settings.embeddings_enabled and self.settings.llm.api_key):
            return None
        from app.catalog.embeddings import META_PATH, OpenAIEmbeddingIndex
        if not META_PATH.exists():
            log.warning("EMBEDDINGS_ENABLED but index not built; run `python -m app.catalog.embeddings`")
            return None
        return OpenAIEmbeddingIndex.load(self.settings)

    def _default_llm(self) -> ChatModel | None:
        try:
            model: ChatModel = OpenAIChatModel(self.settings.llm, self.settings.rate.max_concurrent_llm_calls)
        except LLMConfigError as exc:
            log.warning("LLM disabled, running in degraded mode: %s", exc)
            return None
        if self.settings.llm_cache:
            from app.agent.llm_cache import CachingChatModel
            model = CachingChatModel(model, self.settings.llm.model)
        return model

    def _default_moderator(self) -> Moderator | None:
        """OpenAI's moderation endpoint; unavailable with other providers (LLM_BASE_URL set)."""
        llm = self.settings.llm
        if not (self.settings.moderation_enabled and llm.api_key and not llm.base_url):
            return None
        return OpenAIModerator(openai.OpenAI(api_key=llm.api_key, max_retries=0))

    def _is_catalog_id(self, digits: str) -> bool:
        return digits in self.catalog.by_sku or digits.zfill(12) in self.catalog.by_upc

    def reset(self, session_id: str) -> None:
        self.sessions.reset(session_id)

    def handle(self, text: str, session_id: str | None = None, client_ip: str = "local",
               on_event: EventSink | None = None) -> ChatResponse:
        session = self.sessions.get(session_id)
        with session.lock:  # one turn at a time per chat, so history cannot interleave
            return self._handle(session, text, client_ip, on_event)

    def _handle(self, session, text: str, client_ip: str, on_event: EventSink | None) -> ChatResponse:
        decision = self.rate_limiter.check(session.id, client_ip)
        if not decision.allowed:
            return ChatResponse(session.id, "rate_limited",
                                f"You're sending messages a bit fast ({decision.reason}). "
                                f"Please try again in {decision.retry_after_s} s.",
                                mode="guardrail", retry_after_s=decision.retry_after_s)
        if session.turns >= self.settings.agent.max_history_turns:
            return ChatResponse(session.id, "limit", "This chat has reached its length limit. "
                                "Please start a new chat to continue.", mode="guardrail")

        clean = sanitize(text, self.settings.agent.max_message_chars)
        redacted = redact(clean.text, self._is_catalog_id)
        trace = TurnTrace(session.id, session.turns + 1, redacted.text,
                          input_flags=clean.flags, pii_redacted=redacted.found)

        # Moderation runs before the agent, so a flagged message never reaches the model.
        if not clean.garbled and self.moderator:
            verdict = self.moderator.check(redacted.text)
            if not verdict.available:
                trace.input_flags.append("moderation_unavailable")
            elif verdict.blocked:
                return self._blocked(session, verdict, trace)

        if clean.garbled:
            reply, mode = Reply("clarify", "Sorry, I couldn't read that. What product can I help you "
                                           "find? You can type a need (\"drill for concrete\") or a model "
                                           "number.", suggested_replies=["Cordless drills", "Batteries"]), "guardrail"
        else:
            reply, mode = self._answer(session, redacted.text, trace, on_event)
            if clean.truncated:
                reply.message += "\n\n_(Your message was long, so I only read the first part.)_"

        self.budget.record(trace.cost_usd)
        session.record_turn(redacted.text, reply.message, reply.products)
        trace.response_type = reply.type
        trace.answer_preview = reply.message[:300]
        trace.finish()
        self.traces.write(trace)
        return ChatResponse(
            session_id=session.id,
            type=reply.type,
            message=reply.message,
            products=[self._card(m) for m in reply.products if self.catalog.get(m)],
            suggested_replies=reply.suggested_replies,
            mode=mode,
            session_expired=session.expired and session.turns == 1,
            debug=trace.to_dict(),
        )

    def _blocked(self, session, verdict, trace: TurnTrace) -> ChatResponse:
        """Reply without the LLM. The message is not added to history, so it is never sent on."""
        session.turns += 1
        trace.input_flags.extend(f"moderation:{c}" for c in verdict.categories)
        trace.response_type = "decline"
        trace.answer_preview = verdict.reply[:300]
        trace.finish()
        self.traces.write(trace)
        return ChatResponse(session.id, "decline", verdict.reply, mode="guardrail", debug=trace.to_dict())

    def _answer(self, session, text: str, trace: TurnTrace, on_event: EventSink | None) -> tuple[Reply, str]:
        if self.agent is None:
            trace.fallback = "no_llm_configured"
        elif self.budget.exhausted():
            trace.fallback = "daily_budget_exhausted"
        else:
            try:
                return self.agent.run(session, text, trace, on_event), "agent"
            except LLMError as exc:
                log.error("LLM failure, switching to degraded mode: %s", exc)
                trace.fallback = f"llm_error: {type(exc).__name__}"
        return degraded_reply(self.tool_ctx, session, text, self.settings.support_url), "degraded"

    def _card(self, model: str) -> dict[str, Any]:
        p = self.catalog.get(model)
        view = card(p, self.tool_ctx.today)
        view["image_url"] = p.image_url
        view["catalog_info_as_of"] = p.last_updated
        return view
