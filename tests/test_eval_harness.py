"""The eval harness itself is tested with a scripted LLM, so paid runs don't fail on harness bugs."""

from dataclasses import replace

from app.agent.service import ChatService
from app.config import get_settings
from eval.run import normalise_reply, run_case, summarise
from tests.fakes import ScriptedLLM, final, tool_call


class _NullWriter:
    def write(self, trace):
        pass


def test_reply_normalisation():
    assert normalise_reply("I couldn\u2019t find it; launch January 3, 2026.") == "i couldn't find it; launch 2026-01-03."


def test_run_case_and_summary(catalog):
    llm = ScriptedLLM(
        tool_call("lookup_product", identifier="GBA18V20"),
        final("The GBA18V20 is discontinued; the replacement is GBA18V80C.", products=["GBA18V20"]),
    )
    service = ChatService(settings=replace(get_settings(), today_override="2026-11-30", spend_ledger_path=None),
                          llm=llm, catalog=catalog, trace_writer=_NullWriter())
    case = {"id": "S1-01", "scenario": "exact_lookup", "turns": ["Tell me about the GBA18V20"],
            "expect": {"type": ["answer"], "mention_all": ["GBA18V20", "GBA18V80C"],
                       "mention_any": ["discontinued"], "tools_any": ["lookup_product"]}}
    result = run_case(service, case)
    assert result["passed"], result["checks"]

    summary = summarise([result], "fake-model")
    assert summary["pass_rate_pct"] == 100.0 and summary["cases"] == 1
