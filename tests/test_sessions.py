"""Session handling: server-issued ids, expiry notice, limiter pruning, per-session serialisation."""

import threading
import time

from app.agent.state import SessionStore
from app.config import RateLimits
from app.guardrails.ratelimit import RateLimiter


def test_unknown_client_id_is_not_adopted():
    store = SessionStore()
    session = store.get("made-up-by-client")
    assert session.id != "made-up-by-client"
    assert session.expired


def test_known_id_keeps_its_session():
    store = SessionStore()
    first = store.get(None)
    again = store.get(first.id)
    assert again is first and not first.expired
