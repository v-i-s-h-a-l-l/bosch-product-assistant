"""Nothing the user typed is kept on disk or sent back as debug data by default."""

import base64
from dataclasses import replace

from fastapi.testclient import TestClient

from app.agent.service import ChatResponse, ChatService
from app.api import server
from app.config import get_settings
from app.observability.tracing import ToolTrace, TraceWriter, TurnTrace


def _trace():
    trace = TurnTrace("s1", 1, "my secret question")
    trace.answer_preview = "secret reply"
    trace.tools = [ToolTrace("find_products", {"query": "secret"}, 1.0, "secret output")]
    trace.validator_violations = ["unknown_model: SECRET-1"]
    return trace


def test_traces_hold_no_text_by_default(tmp_path):
    TraceWriter(tmp_path).write(_trace())
    written = next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")
    assert "secret" not in written.lower() and "find_products" in written


def test_text_is_kept_only_when_enabled(tmp_path):
    TraceWriter(tmp_path, include_text=True).write(_trace())
    assert "my secret question" in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")


def test_debug_is_not_sent_to_clients_by_default(monkeypatch):
    monkeypatch.setattr(server, "settings", replace(get_settings(), expose_debug=False))
    data = server.public_view(ChatResponse("s", "answer", "hi", debug={"cost_usd": 1}))
    assert "debug" not in data


def test_password_protects_the_site_but_not_health(monkeypatch, catalog):
    protected = replace(get_settings(), access_password="s3cret", expose_debug=False, spend_ledger_path=None)
    monkeypatch.setattr(server, "settings", protected)
    monkeypatch.setattr(server, "service", ChatService(settings=protected, catalog=catalog))
    client = TestClient(server.app)
    assert client.get("/").status_code == 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401
    good = {"Authorization": "Basic " + base64.b64encode(b"x:s3cret").decode()}
    assert client.get("/", headers=good).status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200 and "spent_total_usd" not in health.json()
