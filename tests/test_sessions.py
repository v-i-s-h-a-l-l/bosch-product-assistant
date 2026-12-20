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


def test_idle_limiter_entries_are_pruned_but_active_ones_kept():
    limiter = RateLimiter(RateLimits())
    limiter.check("idle-chat", "1.1.1.1")
    limiter._session["idle-chat"].updated -= 61          # idle for more than a full window
    limiter._ip_minute["1.1.1.1"].updated -= 61
    limiter.check("active-chat", "2.2.2.2")
    limiter._prune()
    assert "idle-chat" not in limiter._session and "1.1.1.1" not in limiter._ip_minute
    assert "active-chat" in limiter._session and "2.2.2.2" in limiter._ip_minute


def test_pruning_does_not_change_limiting():
    limiter = RateLimiter(RateLimits(session_per_minute=2))
    assert limiter.check("c", "ip").allowed and limiter.check("c", "ip").allowed
    limiter._prune()                                      # bucket is recent, so it must survive
    assert not limiter.check("c", "ip").allowed
