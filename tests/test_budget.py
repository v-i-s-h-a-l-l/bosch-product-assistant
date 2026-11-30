"""Spend protection: the ledger survives restarts, caps stop LLM use, the cache replays for free."""

from dataclasses import replace

from app.agent.llm_cache import CachingChatModel
from app.agent.service import ChatService
from app.config import get_settings
from app.guardrails.ratelimit import BudgetGuard
from tests.fakes import ScriptedLLM, final


class _NullWriter:
    def write(self, trace):
        pass


def test_ledger_persists_across_instances(tmp_path):
    ledger = tmp_path / "spend.json"
    BudgetGuard(2.0, 4.0, ledger).record(1.5)
    restarted = BudgetGuard(2.0, 4.0, ledger)
    assert restarted.spent_total == 1.5
    restarted.record(2.6)
    assert restarted.exhausted()


def test_exhausted_budget_switches_to_degraded_mode(tmp_path, catalog):
    ledger = tmp_path / "spend.json"
    BudgetGuard(2.0, 4.0, ledger).record(5.0)
    llm = ScriptedLLM()  # would raise if called
    settings = replace(get_settings(), spend_ledger_path=ledger)
    service = ChatService(settings=settings, llm=llm, catalog=catalog, trace_writer=_NullWriter())
    response = service.handle("Tell me about GSR18V-535CN")
    assert response.mode == "degraded" and llm.calls == []
    assert response.debug["fallback"] == "daily_budget_exhausted"


def test_cache_replays_identical_requests_for_free(tmp_path):
    inner = ScriptedLLM(final("hello"))
    cached = CachingChatModel(inner, "fake", directory=tmp_path)
    messages = [{"role": "user", "content": "hi"}]
    first = cached.complete(messages, [], "auto", None, 10)
    second = cached.complete(messages, [], "auto", None, 10)  # inner has no responses left
    assert first.content == second.content
    assert second.usage.input_tokens == 0 and second.model == "cache:fake-model"
