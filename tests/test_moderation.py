from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.agent.service import ChatService
from app.config import get_settings
from app.guardrails.moderation import (
    ABUSE_REPLY,
    SELF_HARM_REPLY,
    ModerationResult,
    OpenAIModerator,
)
from tests.fakes import ScriptedLLM, final


class _NullWriter:
    def write(self, trace):
        pass


class _FakeModerator:
    def __init__(self, *results):
        self.results, self.seen = list(results), []

    def check(self, text):
        self.seen.append(text)
        return self.results.pop(0)


def _service(catalog, llm, moderator):
    settings = replace(get_settings(), spend_ledger_path=None)
    return ChatService(settings=settings, llm=llm, catalog=catalog, trace_writer=_NullWriter(),
                       moderator=moderator)


@pytest.mark.parametrize("categories, expected", [
    (["harassment"], ABUSE_REPLY),
    (["violence", "harassment/threatening"], ABUSE_REPLY),
    (["self-harm/intent"], SELF_HARM_REPLY),
])
def test_flagged_message_never_reaches_llm_or_history(catalog, categories, expected):
    llm = ScriptedLLM(final("Hello", type_="clarify"))
    service = _service(catalog, llm, _FakeModerator(ModerationResult(categories), ModerationResult()))
    blocked = service.handle("bad message")
    assert blocked.message == expected and blocked.mode == "guardrail" and llm.calls == []
    service.handle("hi", session_id=blocked.session_id)
    assert all(m["content"] != "bad message" for m in llm.calls[0]["messages"])


def test_moderation_sees_redacted_text_and_fails_open(catalog):
    moderator = _FakeModerator(ModerationResult(available=False))
    service = _service(catalog, ScriptedLLM(final("ok", type_="clarify")), moderator)
    response = service.handle("mail me at jo@example.com")
    assert response.message == "ok"
    assert "jo@example.com" not in moderator.seen[0]
    assert "moderation_unavailable" in response.debug["input_flags"]


def _client(result=None, error=None):
    def create(**_kwargs):
        if error:
            raise error
        return SimpleNamespace(results=[result])
    return SimpleNamespace(moderations=SimpleNamespace(create=create))


def test_openai_moderator_reads_flagged_categories():
    categories = SimpleNamespace(model_dump=lambda by_alias: {"harassment": True, "hate": False})
    out = OpenAIModerator(_client(SimpleNamespace(flagged=True, categories=categories))).check("x")
    assert out.categories == ["harassment"] and out.blocked


def test_openai_moderator_swallows_errors():
    out = OpenAIModerator(_client(error=TimeoutError())).check("x")
    assert not out.available and not out.blocked
