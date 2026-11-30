"""Agent evaluation: `python run.py eval --model gpt-6.1-terra [--transcripts] [--only S1-01 S6-03]`.

Runs every case in eval/cases.yaml through the real ChatService (same path as the UI), applies
deterministic checks, stops at a cost cap, writes eval/results/<tag>.json and regenerates
eval/report.md comparing every model that has been run.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import yaml

from app.agent.service import ChatResponse, ChatService
from app.config import get_settings

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
EXAMPLES_DIR = EVAL_DIR.parent / "examples"
EVAL_TODAY = "2026-11-30"


_WRITTEN_DATE = re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|"
                           r"november|december) (\d{1,2}), (\d{4})")


def normalise_reply(message: str) -> str:
    """Lower-case, straighten apostrophes, and write dates as YYYY-MM-DD before matching."""
    text = message.lower().replace("\u2019", "'")
    return _WRITTEN_DATE.sub(
        lambda m: f"{datetime.strptime(m.group(1), '%B').month:02d}".join((m.group(3) + "-", f"-{int(m.group(2)):02d}")),
        text)


def check(case: dict, response: ChatResponse) -> dict[str, bool]:
    expect = case.get("expect", {})
    text = normalise_reply(response.message)
    tools = {t["name"] for t in response.debug.get("tools", [])}
    checks = {"type": response.type in expect.get("type", [response.type])}
    if expect.get("mention_all"):
        checks["mention_all"] = all(s.lower() in text for s in expect["mention_all"])
    if expect.get("mention_any"):
        checks["mention_any"] = any(s.lower() in text for s in expect["mention_any"])
    if expect.get("not_mention"):
        checks["not_mention"] = not any(s.lower() in text for s in expect["not_mention"])
    if expect.get("tools_any"):
        checks["tools"] = bool(tools & set(expect["tools_any"]))
    checks["grounded"] = response.debug.get("fallback") is None and response.mode == "agent"
    return checks


def run_case(service: ChatService, case: dict) -> dict:
    session_id, turns = None, []
    for user_text in case["turns"]:
        started = time.perf_counter()
        response = service.handle(user_text, session_id, client_ip=f"eval-{case['id']}")
        session_id = response.session_id
        turns.append({
            "user": user_text,
            "type": response.type,
            "mode": response.mode,
            "message": response.message,
            "products": [p["model_number"] for p in response.products],
            "suggested_replies": response.suggested_replies,
            "tools": [{"name": t["name"], "arguments": t["arguments"]} for t in response.debug.get("tools", [])],
            "violations": response.debug.get("validator_violations", []),
            "repaired": response.debug.get("repaired"),
            "fallback": response.debug.get("fallback"),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "cost_usd": response.debug.get("cost_usd", 0.0),
            "usage": response.debug.get("usage", {}),
        })
    checks = check(case, response)
    return {"id": case["id"], "scenario": case["scenario"], "passed": all(checks.values()),
            "checks": checks, "turns": turns}


def summarise(results: list[dict], model: str) -> dict:
    turns = [t for r in results for t in r["turns"]]
    latencies = sorted(t["latency_ms"] for t in turns)

    def rate(predicate) -> float:
        return round(100 * sum(map(predicate, results)) / max(1, len(results)), 1)

    return {
        "model": model,
        "cases": len(results),
        "pass_rate_pct": rate(lambda r: r["passed"]),
        "behaviour_accuracy_pct": rate(lambda r: r["checks"]["type"]),
        "fact_accuracy_pct": rate(lambda r: all(v for k, v in r["checks"].items() if k.startswith(("mention", "not_")))),
        "hallucination_caught_pct": round(100 * sum(bool(t["violations"]) for t in turns) / max(1, len(turns)), 1),
        "unresolved_hallucination_pct": round(100 * sum(t["fallback"] == "evidence_only_reply" for t in turns)
                                              / max(1, len(turns)), 1),
        "latency_p50_ms": latencies[len(latencies) // 2] if latencies else 0,
        "latency_p95_ms": latencies[int(len(latencies) * 0.95) - 1] if latencies else 0,
        "avg_cost_per_turn_usd": round(statistics.mean(t["cost_usd"] for t in turns), 5) if turns else 0,
        "total_cost_usd": round(sum(t["cost_usd"] for t in turns), 4),
        "avg_input_tokens_per_turn": round(statistics.mean(t["usage"].get("input_tokens", 0) for t in turns)) if turns else 0,
    }


def write_report() -> None:
    summaries = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        summaries.append((path.stem, data["summary"], data["results"]))
    lines = ["# Evaluation report", "",
             "Generated by `python run.py eval`. Cases: `eval/cases.yaml` (scenarios S1-S13); `*-hard` rows use `eval/cases_hard.yaml`. "
             "Checks are deterministic: reply type, required/forbidden facts, expected tool use, and "
             "grounding (no unresolved validator violation, no fallback).", "",
             "| Run | Model | Pass | Behaviour | Facts | Hallucination caught* | Unresolved | p50 ms | p95 ms | $/turn | Total $ |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, s, _ in summaries:
        lines.append(f"| {tag} | {s['model']} | {s['pass_rate_pct']}% | {s['behaviour_accuracy_pct']}% | "
                     f"{s['fact_accuracy_pct']}% | {s['hallucination_caught_pct']}% | "
                     f"{s['unresolved_hallucination_pct']}% | {s['latency_p50_ms']} | {s['latency_p95_ms']} | "
                     f"{s['avg_cost_per_turn_usd']} | {s['total_cost_usd']} |")
    lines += ["", "\\* share of turns where the validator flagged a draft answer (then repaired it). "
              "*Unresolved* = repair failed and the evidence-only fallback was shown.", ""]
    for tag, _, results in summaries:
        failed = [r for r in results if not r["passed"]]
        lines.append(f"## Failures in {tag} ({len(failed)})")
        lines.append("")
        lines.extend(f"- **{r['id']}** ({r['scenario']}): failed "
                     f"{', '.join(k for k, v in r['checks'].items() if not v)}" for r in failed)
        lines.append("")
    (EVAL_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def write_transcript(result: dict, model: str) -> None:
    EXAMPLES_DIR.mkdir(exist_ok=True)
    lines = [f"# {result['id']} — {result['scenario'].replace('_', ' ')}", "",
             f"Model: `{model}` · checks: {'PASS' if result['passed'] else 'FAIL'} "
             f"({', '.join(f'{k}={v}' for k, v in result['checks'].items())})", ""]
    for i, turn in enumerate(result["turns"], 1):
        tools = ", ".join(f"`{t['name']}({json.dumps(t['arguments'], ensure_ascii=False)})`" for t in turn["tools"])
        lines += [f"### Turn {i}", "", f"**User:** {turn['user']}", "",
                  f"**Assistant** _(type: {turn['type']})_:", "", turn["message"], ""]
        if turn.get("suggested_replies"):
            options = " · ".join(f"`{s}`" for s in turn["suggested_replies"])
            lines += [f"_Quick-reply options:_ {options}", ""]
        meta = [f"tools: {tools or 'none'}", f"latency: {turn['latency_ms']} ms", f"cost: ${turn['cost_usd']}"]
        if turn["violations"]:
            meta.append(f"validator flagged: {'; '.join(turn['violations'])} (repaired={turn['repaired']})")
        lines += ["<sub>" + " · ".join(meta) + "</sub>", ""]
    (EXAMPLES_DIR / f"{result['id']}-{result['scenario']}.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Override LLM_MODEL for this run.")
    parser.add_argument("--base-url", help="Override LLM_BASE_URL (OpenAI-compatible providers).")
    parser.add_argument("--cases", default=str(EVAL_DIR / "cases.yaml"))
    parser.add_argument("--only", nargs="*", help="Case ids to run.")
    parser.add_argument("--core", action="store_true", help="Only the 16 core cases (cheap model comparison).")
    parser.add_argument("--cache", action="store_true", help="Record/replay LLM responses (re-runs cost $0).")
    parser.add_argument("--max-cost", type=float, default=0.75, help="Stop when this run has spent this much (USD).")
    parser.add_argument("--transcripts", action="store_true", help="Write examples/*.md transcripts.")
    parser.add_argument("--tag", help="Result file name (default: model + timestamp).")
    args = parser.parse_args()

    base = get_settings()
    llm = replace(base.llm, model=args.model or base.llm.model, fallback_model=None,
                  base_url=args.base_url or base.llm.base_url)
    # Generous rate limits for the harness; the global spend caps (logs/spend.json) still apply.
    rate = replace(base.rate, session_per_minute=1000, ip_per_minute=1000, ip_per_day=100_000)
    settings = replace(base, llm=llm, rate=rate, today_override=EVAL_TODAY, llm_cache=args.cache or base.llm_cache)
    service = ChatService(settings=settings)
    if service.agent is None:
        print("No LLM configured (set OPENAI_API_KEY in .env). Aborting eval.", file=sys.stderr)
        return 1

    cases = yaml.safe_load(Path(args.cases).read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] in set(args.only)]
    if args.core:
        cases = [c for c in cases if c.get("core")]
    print(f"Running {len(cases)} cases on {llm.model}; run cap ${args.max_cost}, "
          f"spent so far ${service.budget.spent_total:.4f} of ${service.budget.total_budget_usd} total.")

    results, spent = [], 0.0
    for case in cases:
        if spent >= args.max_cost:
            print(f"Run cost cap ${args.max_cost} reached; stopping.")
            break
        if service.budget.exhausted():
            print("Global spend cap reached (logs/spend.json); stopping to protect the demo budget.")
            break
        result = run_case(service, case)
        spent += sum(t["cost_usd"] for t in result["turns"])
        results.append(result)
        failed = [k for k, v in result["checks"].items() if not v]
        print(f"{'PASS' if result['passed'] else 'FAIL'} {case['id']:<7} {case['scenario']:<26} "
              f"{'' if result['passed'] else 'failed: ' + ', '.join(failed)}  (${spent:.4f})")
        if args.transcripts:
            write_transcript(result, llm.model)

    summary = summarise(results, llm.model)
    RESULTS_DIR.mkdir(exist_ok=True)
    tag = args.tag or f"{llm.model}-{datetime.now():%Y%m%d-%H%M}"
    (RESULTS_DIR / f"{tag}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1,
                                                        ensure_ascii=False), encoding="utf-8")
    write_report()
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
