"""Performance benchmark, free to run (no API calls): `python -m eval.benchmark`.

Measures ingest, startup, memory, tool latency and behaviour under concurrent load, and summarises
the token / latency / cost figures recorded by the paid eval runs. Writes eval/performance.md.

The load test uses a *simulated* model (fixed delay per call), so it shows how this application
queues requests; it says nothing about the provider's rate limits or latency under load.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import statistics
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import psutil

from app.agent.llm_client import LLMResponse, ToolCall
from app.agent.service import ChatService
from app.catalog.repository import Catalog
from app.catalog.search import Retriever
from app.config import get_settings
from app.ingest.pipeline import build_products, file_sha256, read_rows, write_database
from app.observability.tracing import Usage
from app.tools.context import ToolContext
from app.tools.registry import execute_tool

EVAL_DIR = Path(__file__).resolve().parent
SIMULATED_CALL_S = 3.0          # two calls per turn is about the measured 6 s
CONCURRENCY = (1, 10, 18, 36, 72)

TOOL_CALLS = [
    ("lookup_product", {"identifier": "GBA18V20"}),
    ("lookup_product", {"identifier": "GBH18V-100"}),
    ("find_products", {"query": "cut ceramic tile"}),
    ("find_products", {"filters": {"product_type": "Impact Driver", "motor_type": "Brushless", "max_price": 200}}),
    ("get_variants", {"model": "GSR18V-535CN"}),
    ("compare_products", {"models": ["GDR18V-250N", "GDR18V-75CN"]}),
    ("check_compatibility", {"item": "GBA18V80C", "target": "GSR18V-535CN"}),
    ("get_alternatives", {"model": "GSR18V-30B15"}),
]


class SimulatedLLM:
    """One tool call, then a final answer; each call takes SIMULATED_CALL_S."""

    def __init__(self, max_concurrency: int):
        self._slots = threading.BoundedSemaphore(max_concurrency)

    def complete(self, messages, tools, tool_choice, response_format, timeout_s):
        with self._slots:
            time.sleep(SIMULATED_CALL_S)
        if messages[-1]["role"] != "tool":
            call = ToolCall("c1", "lookup_product", json.dumps({"identifier": "GBA18V20"}))
            return LLMResponse(None, [call], Usage(), "simulated")
        body = {"type": "clarify", "message": "Which tool is it for?", "products": [], "suggested_replies": []}
        return LLMResponse(json.dumps(body), [], Usage(), "simulated")


class _NoTrace:
    def write(self, trace):
        pass


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def build_metrics() -> list[tuple[str, str]]:
    settings = get_settings()
    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / "bench.db"
        started = time.perf_counter()
        products = build_products(read_rows(settings.csv_path))
        write_database(products, db, file_sha256(settings.csv_path))
        ingest_s, db_mb = time.perf_counter() - started, db.stat().st_size / 1e6

    process = psutil.Process(os.getpid())
    before = process.memory_info().rss
    started = time.perf_counter()
    catalog = Catalog.load(settings.db_path)
    Retriever(catalog)
    load_s = time.perf_counter() - started
    memory_mb = (process.memory_info().rss - before) / 1e6
    return [
        ("Ingest CSV into SQLite", f"{ingest_s:.2f} s for {len(products):,} products"),
        ("Database size", f"{db_mb:.1f} MB"),
        ("Catalog load at startup", f"{load_s:.2f} s"),
        ("Memory used by the loaded catalog", f"about {memory_mb:.0f} MB"),
    ]


def tool_latency(repeats: int = 50) -> list[tuple[str, float, float]]:
    settings = get_settings()
    catalog = Catalog.load(settings.db_path)
    ctx = ToolContext(catalog, Retriever(catalog), settings.today)
    rows = []
    for name, args in TOOL_CALLS:
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            execute_tool(ctx, name, json.dumps(args), settings.agent.tool_result_max_chars)
            samples.append((time.perf_counter() - started) * 1000)
        label = f"`{name}` {json.dumps(args)}"
        rows.append((label, statistics.median(samples), percentile(samples, 0.95)))
    return rows


def load_test() -> list[dict]:
    base = get_settings()
    rate = replace(base.rate, session_per_minute=10**6, ip_per_minute=10**6, ip_per_day=10**9,
                   daily_budget_usd=10**9, total_budget_usd=10**9)
    settings = replace(base, rate=rate, spend_ledger_path=None)
    service = ChatService(settings=settings, llm=SimulatedLLM(rate.max_concurrent_llm_calls),
                          trace_writer=_NoTrace())

    async def one(index: int) -> tuple[float, bool]:
        started = time.perf_counter()
        # the same hand-off the web server uses: a blocking turn on the default thread pool
        response = await asyncio.to_thread(service.handle, "Is the GBA18V20 available?", None, f"load-{index}")
        return time.perf_counter() - started, response.mode == "agent" and not response.debug.get("fallback")

    async def level(users: int) -> dict:
        started = time.perf_counter()
        outcomes = await asyncio.gather(*(one(i) for i in range(users)))
        wall = time.perf_counter() - started
        latencies = [seconds for seconds, _ in outcomes]
        return {"users": users, "p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95),
                "throughput": users / wall, "failed": sum(not ok for _, ok in outcomes)}

    results = []
    for users in CONCURRENCY:
        results.append(asyncio.run(level(users)))
        print(f"  load: {results[-1]}")
    return results


def recorded_eval(tag: str) -> dict | None:
    path = EVAL_DIR / "results" / f"{tag}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    turns = [turn for result in data["results"] for turn in result["turns"]]
    tokens_in = sum(t["usage"].get("input_tokens", 0) for t in turns)
    cached = sum(t["usage"].get("cached_input_tokens", 0) for t in turns)
    latencies = [t["latency_ms"] / 1000 for t in turns]
    return {
        "model": data["summary"]["model"], "turns": len(turns),
        "p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95), "max": max(latencies),
        "tools": sum(len(t["tools"]) for t in turns) / len(turns),
        "input": tokens_in / len(turns),
        "output": sum(t["usage"].get("output_tokens", 0) for t in turns) / len(turns),
        "cached_pct": 100 * cached / tokens_in if tokens_in else 0,
        "cost": sum(t["cost_usd"] for t in turns) / len(turns),
        "repaired": sum(bool(t.get("repaired")) for t in turns),
        "fallbacks": sum(bool(t.get("fallback")) for t in turns),
    }


def main() -> None:
    lines = ["# Performance report", "",
             f"Generated by `python -m eval.benchmark` on {platform.system()} {platform.release()}, "
             f"Python {platform.python_version()}, {os.cpu_count()} logical CPUs.", "",
             "## Local components (no model calls)", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in build_metrics()]
    lines += ["", "| Tool call | p50 ms | p95 ms |", "|---|---|---|"]
    lines += [f"| {label} | {p50:.1f} | {p95:.1f} |" for label, p50, p95 in tool_latency()]

    lines += ["", "## Real model turns (from the final eval runs)", "",
              "| Model | Turns | p50 s | p95 s | max s | Tool calls | Input tok | Cached | Output tok | $/turn "
              "| Repairs | Fallbacks |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag in ("terra-final", "terra-final-hard", "luna-final"):
        if r := recorded_eval(tag):
            lines.append(f"| {r['model']} ({tag}) | {r['turns']} | {r['p50']:.1f} | {r['p95']:.1f} | {r['max']:.1f} "
                         f"| {r['tools']:.2f} | {r['input']:.0f} | {r['cached_pct']:.0f}% | {r['output']:.0f} "
                         f"| {r['cost']:.4f} | {r['repaired']} | {r['fallbacks']} |")

    print("Running load test (about a minute)...")
    lines += ["", "## Concurrent load, simulated model", "",
              f"All users send one message at the same moment. Each turn makes two model calls of "
              f"{SIMULATED_CALL_S:.0f} s. One server process. Not a test of the provider's rate limits.", "",
              "| Simultaneous users | p50 s | p95 s | Turns per second | Failed or fallback |", "|---|---|---|---|---|"]
    lines += [f"| {r['users']} | {r['p50']:.1f} | {r['p95']:.1f} | {r['throughput']:.1f} | {r['failed']} |"
              for r in load_test()]
    lines += ["", "The limit is the number of concurrent model calls (16); beyond it requests queue. "
              "The service is called directly, not over HTTP."]
    (EVAL_DIR / "performance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote eval/performance.md")


if __name__ == "__main__":
    main()
