"""The agent loop: a small, explicit tool-calling loop with hard limits.

Per user turn: at most `max_rounds` LLM calls and `max_tool_calls` tool executions within
`turn_deadline_s`. The final reply is structured JSON, checked by the grounding validator;
one repair round is allowed, after which a deterministic, evidence-only reply is returned.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from app.agent.llm_client import ChatModel, LLMResponse
from app.agent.prompts import (
    FINAL_ANSWER_SCHEMA,
    REPAIR_INSTRUCTION,
    SHORTEN_INSTRUCTION,
    context_message,
    system_prompt,
)
from app.agent.state import Session
from app.agent.validator import Violation, validate_answer
from app.config import Settings
from app.observability.tracing import ToolTrace, TurnTrace, estimate_cost
from app.tools.context import ToolContext
from app.tools.registry import execute_tool, openai_tool_schemas
from app.tools.views import card

REPLY_TYPES = ("answer", "clarify", "dont_know", "decline")
_MIN_SECONDS_FOR_TOOL_ROUND = 8.0

EventSink = Callable[[dict], None]


@dataclass
class Reply:
    type: str
    message: str
    products: list[str] = field(default_factory=list)
    suggested_replies: list[str] = field(default_factory=list)


class Agent:
    def __init__(self, llm: ChatModel, tool_ctx: ToolContext, settings: Settings):
        self.llm = llm
        self.ctx = tool_ctx
        self.settings = settings
        self.limits = settings.agent
        self._tools = openai_tool_schemas()
        self._system = system_prompt(settings.support_url)

    def run(self, session: Session, user_text: str, trace: TurnTrace,
            on_event: EventSink | None = None) -> Reply:
        emit = on_event or (lambda _event: None)
        deadline = time.monotonic() + self.limits.turn_deadline_s
        messages = self._build_messages(session, user_text)
        tool_calls_used = 0
        repaired = False
        shortened = False
        turn_products: list[str] = []
        allowed_user_text = "\n".join([*session.user_text, user_text])

        for round_no in range(self.limits.max_rounds + 1):  # +1 leaves room for a repair round
            remaining = deadline - time.monotonic()
            if remaining < 2:
                break
            tools_allowed = (tool_calls_used < self.limits.max_tool_calls
                             and round_no < self.limits.max_rounds - 1
                             and remaining > _MIN_SECONDS_FOR_TOOL_ROUND)
            emit({"type": "status", "text": "Thinking…" if round_no == 0 else "Putting the answer together…"})
            response = self.llm.complete(messages, self._tools, "auto" if tools_allowed else "none",
                                         FINAL_ANSWER_SCHEMA, remaining)
            self._account(trace, response)

            if response.truncated:  # never show or execute a cut-off response
                if shortened:
                    trace.fallback = "truncated_reply"
                    return evidence_only_reply(session, Reply("answer", "", turn_products), [], self.ctx)
                shortened = True
                trace.input_flags.append("output_truncated")
                messages.append({"role": "system", "content": SHORTEN_INSTRUCTION})
                continue

            if response.tool_calls and tools_allowed:
                messages.append(_assistant_tool_message(response))
                for call in response.tool_calls:
                    if tool_calls_used >= self.limits.max_tool_calls:
                        output = json.dumps({"error": "Tool-call limit reached. Answer with what you have."})
                    else:
                        tool_calls_used += 1
                        output = self._run_tool(session, call.name, call.arguments, trace, emit, turn_products)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                continue

            reply = parse_reply(response.content)
            reply.products = [m for m in reply.products if m in session.ledger.models][:6]
            violations = validate_answer(reply.message, reply.products, session.ledger, self.ctx.catalog,
                                         allowed_user_text, {self.settings.support_url.split(" ")[0]})
            if not violations:
                return reply
            trace.validator_violations.extend(str(v) for v in violations)
            if repaired or round_no >= self.limits.max_rounds:
                trace.fallback = "evidence_only_reply"
                return evidence_only_reply(session, reply, violations, self.ctx)
            repaired = trace.repaired = True
            emit({"type": "status", "text": "Double-checking facts…"})
            messages.append({"role": "assistant", "content": response.content or ""})
            messages.append({"role": "system", "content": REPAIR_INSTRUCTION.format(
                violations="\n".join(f"- {v}" for v in violations))})

        trace.fallback = "loop_exhausted"
        return evidence_only_reply(session, Reply("answer", "", turn_products), [], self.ctx)

    # ---- helpers ------------------------------------------------------------------------

    def _build_messages(self, session: Session, user_text: str) -> list[dict]:
        """Stable parts first so the provider's prompt cache covers them: system prompt (+ tool
        schemas), then history, which only ever grows. The per-turn context changes every turn,
        so it goes last, just before the new user message."""
        # Every turn is kept verbatim (sessions are capped at max_history_turns), so late
        # references to early turns still resolve.
        history = session.history[-2 * self.limits.max_history_turns:]
        return [
            {"role": "system", "content": self._system},
            *history,
            {"role": "system", "content": context_message(session, self.ctx.catalog, self.ctx.today)},
            {"role": "user", "content": user_text},
        ]

    def _run_tool(self, session: Session, name: str, arguments: str, trace: TurnTrace, emit: EventSink,
                  turn_products: list[str]) -> str:
        emit({"type": "status", "text": _describe_tool(name, arguments)})
        started = time.perf_counter()
        execution = execute_tool(self.ctx, name, arguments, self.limits.tool_result_max_chars)
        if execution.result:
            session.ledger.add(execution.result.products, execution.output)
            turn_products.extend(p.model_number for p in execution.result.products
                                 if p.model_number not in turn_products)
        trace.tools.append(ToolTrace(
            name=name, arguments=execution.arguments,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
            output_preview=execution.output[:400], error=execution.error,
        ))
        emit({"type": "tool", "name": name, "arguments": execution.arguments, "error": execution.error})
        return execution.output

    def _account(self, trace: TurnTrace, response: LLMResponse) -> None:
        trace.llm_calls += 1
        trace.usage += response.usage
        if response.model not in trace.models_used:
            trace.models_used.append(response.model)
        llm = self.settings.llm
        trace.cost_usd = round(estimate_cost(trace.usage, llm.price_input_per_m,
                                             llm.price_cached_input_per_m, llm.price_output_per_m), 6)


def parse_reply(content: str | None) -> Reply:
    """Parse the structured reply; tolerate providers that ignore the JSON schema."""
    text = (content or "").strip()
    data = None
    if text:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                except json.JSONDecodeError:
                    data = None
    if not isinstance(data, dict) or not isinstance(data.get("message"), str):
        return Reply(type="answer", message=text or "Sorry, I couldn't produce an answer. Could you rephrase?")
    reply_type = data.get("type") if data.get("type") in REPLY_TYPES else "answer"
    return Reply(
        type=reply_type,
        message=data["message"].strip(),
        products=[str(m) for m in data.get("products") or [] if m][:6],
        suggested_replies=[str(s) for s in data.get("suggested_replies") or [] if s][:4],
    )


def evidence_only_reply(session: Session, draft: Reply | None, violations: list[Violation],
                        ctx: ToolContext) -> Reply:
    """Deterministic reply built only from tool data, used when the LLM's answer can't be verified."""
    models = (draft.products if draft else []) or session.focus or []
    products = [p for m in models if m in session.ledger.models and (p := ctx.catalog.get(m))][:4]
    if not products:
        return Reply(type="dont_know",
                     message="I couldn't verify an answer from the catalog for that. Could you rephrase, "
                             "or give me a model number to look up?")
    lines = ["Here is what the catalog lists (verified):", ""]
    for p in products:
        view = card(p, ctx.today)
        status = f" — {p.status}" if p.status != "Active" else ""
        note = f" {view['status_note']}" if view.get("status_note") else ""
        lines.append(f"- **{p.model_number}** {p.product_name}{status}. MSRP ${p.msrp_usd:,.2f} "
                     f"(list price; retailer prices may vary).{note} [Product page]({p.product_url})")
    return Reply(type="answer", message="\n".join(lines), products=[p.model_number for p in products])


def _assistant_tool_message(response: LLMResponse) -> dict:
    return {
        "role": "assistant",
        "content": response.content,
        "tool_calls": [{"id": c.id, "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments}} for c in response.tool_calls],
    }


def _describe_tool(name: str, arguments: str) -> str:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        args = {}
    return {
        "lookup_product": f"Looking up {args.get('identifier', 'the product')}…",
        "find_products": "Searching the catalog…",
        "get_variants": f"Listing variants of {args.get('model', 'the product')}…",
        "compare_products": "Comparing products…",
        "check_compatibility": "Checking compatibility…",
        "get_alternatives": "Finding alternatives…",
    }.get(name, "Working…")
