"""Agent loop, validator and service behaviour with a scripted LLM (no network)."""

from dataclasses import replace

import httpx
import openai
import pytest

from app.agent.llm_client import LLMUnavailable, OpenAIChatModel
from app.agent.service import ChatService
from app.config import get_settings
from tests.conftest import TODAY
from tests.fakes import DownLLM, ScriptedLLM, final, tool_call


class _NullWriter:
    def write(self, trace):
        self.last = trace


@pytest.fixture
def make_service(catalog):
    def _make(llm):
        # spend_ledger_path=None: tests must never touch the real budget ledger
        settings = replace(get_settings(), today_override=TODAY.isoformat(), spend_ledger_path=None)
        return ChatService(settings=settings, llm=llm, catalog=catalog, trace_writer=_NullWriter())
    return _make


def test_grounded_answer_passes(make_service):
    llm = ScriptedLLM(
        tool_call("lookup_product", identifier="GBA18V20"),
        final("The **GBA18V20** is Discontinued; the official replacement is **GBA18V80C** "
              "(MSRP $209.00, list price).", products=["GBA18V20", "GBA18V80C"]),
    )
    response = make_service(llm).handle("Tell me about the GBA18V20")
    assert response.mode == "agent"
    assert response.debug["validator_violations"] == []
    assert [p["model_number"] for p in response.products] == ["GBA18V20", "GBA18V80C"]
    assert response.debug["tools"][0]["name"] == "lookup_product"


def test_hallucinated_price_triggers_repair(make_service):
    llm = ScriptedLLM(
        tool_call("lookup_product", identifier="GDR18V-250N"),
        final("Sure, the GDR18V-250N costs $10.", products=["GDR18V-250N"]),
        final("The GDR18V-250N has an MSRP of $109.00 (list price; retailer prices may vary).",
              products=["GDR18V-250N"]),
    )
    response = make_service(llm).handle("What's the price of the GDR18V-250N?")
    assert response.debug["repaired"] is True
    assert "$109.00" in response.message
    assert any("ungrounded_price" in v for v in response.debug["validator_violations"])


def test_persistent_hallucination_falls_back_to_evidence(make_service):
    bad = final("It is the GSR99X-1 at $1.", products=["GBA18V20"])
    llm = ScriptedLLM(tool_call("lookup_product", identifier="GBA18V20"), bad, bad)
    response = make_service(llm).handle("GBA18V20?")
    assert response.debug["fallback"] == "evidence_only_reply"
    assert "verified" in response.message and "$76.99" in response.message


def test_parts_in_box_contents_and_sizes_are_not_flagged(make_service):
    llm = ScriptedLLM(
        tool_call("lookup_product", identifier="GSB18V-190B"),
        final("The GSB18V-190B includes the GAL18V-40 charger and a GBA18V40C battery; 1/2-in chuck, 1/4-inch bits."),
    )
    response = make_service(llm).handle("Does the GSB18V-190B come with a charger?")
    assert response.debug["validator_violations"] == []


def test_status_must_be_mentioned_for_non_active(make_service):
    llm = ScriptedLLM(
        tool_call("lookup_product", identifier="GBA18V40P"),
        final("The GBA18V40P is a 4 Ah PROFACTOR battery.", products=["GBA18V40P"]),
        final("The GBA18V40P is temporarily out of stock according to the catalog.", products=["GBA18V40P"]),
    )
    response = make_service(llm).handle("Is the GBA18V40P available?")
    assert any("status_omitted" in v for v in response.debug["validator_violations"])
    assert "out of stock" in response.message


def test_tool_call_cap_forces_final_answer(make_service):
    llm = ScriptedLLM(*[tool_call("find_products", query="drill")] * 3,
                      final("Here are some drills.", type_="answer"))
    service = make_service(llm)
    response = service.handle("drills")
    assert response.type == "answer"
    assert llm.calls[-1]["tool_choice"] == "none"
    assert len(response.debug["tools"]) <= get_settings().agent.max_tool_calls


def test_llm_outage_uses_degraded_mode(make_service):
    response = make_service(DownLLM()).handle("Tell me about GSR18V-535CN")
    assert response.mode == "degraded"
    assert "GSR18V-535CN" in response.message and "MSRP $70.99" in response.message


def test_no_llm_configured_still_answers_lookups(make_service):
    service = make_service(None)
    service.agent = None
    response = service.handle("Price of GBH18V-100?")
    assert response.mode == "degraded" and "variants" in response.message


def test_pii_is_redacted_but_skus_and_upcs_survive(make_service):
    llm = ScriptedLLM(final("I can't help with orders.", type_="decline"))
    service = make_service(llm)
    response = service.handle("My email is jo@example.com, phone 415-555-0134, SKU 1638637940, UPC 000346265422")
    user_text = response.debug["user_text"]
    assert "[EMAIL]" in user_text and "[PHONE]" in user_text
    assert "1638637940" in user_text and "000346265422" in user_text
    sent_to_llm = llm.calls[0]["messages"][-1]["content"]
    assert "jo@example.com" not in sent_to_llm


def test_garbled_input_skips_llm(make_service):
    llm = ScriptedLLM()
    response = make_service(llm).handle("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%$$$$$$$$$$$$$$$$$")
    assert response.type == "clarify" and llm.calls == []


def test_rate_limit_per_session(make_service):
    service = make_service(None)
    service.agent = None
    session_id = service.handle("GBA18V20").session_id
    for _ in range(get_settings().rate.session_per_minute):
        last = service.handle("GBA18V20", session_id=session_id)
    assert last.type == "rate_limited" and last.retry_after_s >= 1


def test_follow_up_uses_session_state(make_service):
    llm = ScriptedLLM(
        tool_call("lookup_product", identifier="GSR18V-535CN"),
        final("The GSR18V-535CN is a compact drill/driver, MSRP $70.99.", products=["GSR18V-535CN"]),
        final("Yes: GSR18V-535CB is the kit with one battery, MSRP $169.00, which is $98.01 more.",
              products=["GSR18V-535CB"]),
    )
    service = make_service(llm)
    first = service.handle("Tell me about GSR18V-535CN")
    second = service.handle("Is there a kit version, and how much more is it?", session_id=first.session_id)
    messages = llm.calls[-1]["messages"]
    context = messages[-2]["content"]  # dynamic context sits just before the new user message
    assert messages[-2]["role"] == "system" and "GSR18V-535CN" in context
    assert messages[1]["role"] == "user"  # history follows the static prefix (cacheable)
    assert second.debug["validator_violations"] == []  # $98.01 = difference of two evidence prices


def _cut_off():
    response = final("half an ans")
    response.content, response.truncated = '{"type":"answer","message":"The GBA', True
    return response


def test_truncated_reply_is_retried_shorter(make_service):
    llm = ScriptedLLM(_cut_off(), final("Which product do you mean?", type_="clarify"))
    response = make_service(llm).handle("tell me everything")
    assert response.message == "Which product do you mean?"
    assert "cut off" in llm.calls[-1]["messages"][-1]["content"]


def test_twice_truncated_reply_never_shows_raw_json(make_service):
    llm = ScriptedLLM(tool_call("lookup_product", identifier="GBA18V20"), _cut_off(), _cut_off())
    response = make_service(llm).handle("GBA18V20")
    assert response.debug["fallback"] == "truncated_reply"
    assert '{"type"' not in response.message and "GBA18V20" in response.message


def test_early_turns_stay_in_history(make_service):
    llm = ScriptedLLM(*[final(f"reply {i}", type_="clarify") for i in range(12)])
    service = make_service(llm)
    service.rate_limiter.limits = replace(service.rate_limiter.limits, session_per_minute=100, ip_per_minute=100)
    session_id = service.handle("my first question").session_id
    for i in range(11):
        service.handle(f"question {i}", session_id=session_id)
    assert any(m["content"] == "my first question" for m in llm.calls[-1]["messages"])


# ---- LLM client resilience ------------------------------------------------------------------

def _rate_limit_error():
    request = httpx.Request("POST", "https://api.example/v1/chat/completions")
    return openai.RateLimitError("rate limited", response=httpx.Response(429, request=request,
                                                                         headers={"retry-after": "0"}), body=None)


def test_client_retries_then_falls_back(monkeypatch):
    settings = replace(get_settings().llm, api_key="test", model="primary", fallback_model="backup", max_retries=1)
    client = OpenAIChatModel(settings)
    seen = []

    def fake_call(model, *args):
        seen.append(model)
        if model == "primary":
            raise _rate_limit_error()
        return final("ok")

    monkeypatch.setattr(client, "_call", fake_call)
    response = client.complete([], [], "auto", None, timeout_s=10)
    assert seen == ["primary", "primary", "backup"]
    assert response.content


def test_reasoning_effort_downgrades_to_none_then_omits():
    client = OpenAIChatModel(replace(get_settings().llm, api_key="test", model="m", fallback_model=None))
    error = "Function tools with reasoning_effort are not supported. Set reasoning_effort to 'none'."
    assert client._downgrade("m", error) and client._compat["m"].reasoning == "none"
    assert client._downgrade("m", error) and client._compat["m"].reasoning == "omit"
    assert not client._downgrade("m", error)


def test_client_raises_unavailable_when_all_fail(monkeypatch):
    settings = replace(get_settings().llm, api_key="test", model="primary", fallback_model=None, max_retries=1)
    client = OpenAIChatModel(settings)
    monkeypatch.setattr(client, "_call", lambda *a: (_ for _ in ()).throw(_rate_limit_error()))
    with pytest.raises(LLMUnavailable):
        client.complete([], [], "auto", None, timeout_s=10)


def test_stale_session_id_is_flagged_and_replaced(make_service):
    service = make_service(None)
    service.agent = None
    response = service.handle("GBA18V20", session_id="stale-id")
    assert response.session_expired and response.session_id != "stale-id"
    assert not service.handle("GBA18V20", session_id=response.session_id).session_expired
    assert not service.handle("GBA18V20").session_expired


def test_concurrent_turns_on_one_session_run_one_at_a_time(make_service):
    import threading
    import time

    class SlowLLM(ScriptedLLM):
        active = peak = 0

        def complete(self, *args, **kwargs):
            SlowLLM.active += 1
            SlowLLM.peak = max(SlowLLM.peak, SlowLLM.active)
            time.sleep(0.1)
            SlowLLM.active -= 1
            return super().complete(*args, **kwargs)

    llm = SlowLLM(final("Which one?", type_="clarify"), final("Which one?", type_="clarify"))
    service = make_service(llm)
    first_id = service.handle("hello").session_id
    llm.responses = [final("Which one?", type_="clarify"), final("Which one?", type_="clarify")]
    threads = [threading.Thread(target=service.handle, args=("hi", first_id)) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert SlowLLM.peak == 1
    roles = [m["role"] for m in service.sessions.get(first_id).history]
    assert roles == ["user", "assistant"] * 3
