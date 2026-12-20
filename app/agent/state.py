"""Per-session conversation state, evidence ledger and an in-memory TTL session store."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from itertools import combinations

from app.catalog.models import Product

_PRICE_TOLERANCE = 0.011
_MAX_PAIRWISE_PRICES = 150


@dataclass
class EvidenceLedger:
    """Everything tools have returned in this session: the only facts an answer may use."""

    models: set[str] = field(default_factory=set)
    prices: set[float] = field(default_factory=set)
    urls: set[str] = field(default_factory=set)
    outputs: deque[str] = field(default_factory=lambda: deque(maxlen=60))

    def add(self, products: list[Product], tool_output: str) -> None:
        for p in products:
            self.models.add(p.model_number)
            self.prices.add(round(p.msrp_usd, 2))
            self.urls.add(p.product_url)
        self.outputs.append(tool_output)

    @property
    def text(self) -> str:
        return "\n".join(self.outputs)

    def price_supported(self, value: float, extra_numbers: set[float]) -> bool:
        """A price is grounded if it is an evidence MSRP, a number a tool computed, or the
        difference / sum of two evidence MSRPs (e.g. 'the kit costs $120 more')."""
        candidates = self.prices | extra_numbers
        if any(abs(value - c) <= _PRICE_TOLERANCE for c in candidates):
            return True
        prices = sorted(self.prices)[:_MAX_PAIRWISE_PRICES]
        return any(abs(value - abs(a - b)) <= _PRICE_TOLERANCE or abs(value - (a + b)) <= _PRICE_TOLERANCE
                   for a, b in combinations(prices, 2))


@dataclass
class Session:
    id: str
    history: list[dict] = field(default_factory=list)   # user + final assistant messages only
    ledger: EvidenceLedger = field(default_factory=EvidenceLedger)
    focus: list[str] = field(default_factory=list)       # model numbers the last answer was about
    last_list: list[str] = field(default_factory=list)   # numbered list for "the second one"
    user_text: list[str] = field(default_factory=list)   # redacted user messages (validator allow-list)
    turns: int = 0
    expired: bool = False                                # client sent an id we no longer know
    last_seen: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record_turn(self, user_message: str, answer_message: str, products: list[str]) -> None:
        self.turns += 1
        self.user_text.append(user_message)
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": answer_message})
        if products:
            self.focus = products[:6]
            if len(products) > 1:
                self.last_list = products[:10]


class SessionStore:
    """In-memory, TTL-bounded. Nothing is persisted beyond the session."""

    def __init__(self, ttl_s: int = 1800, max_sessions: int = 5000):
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str | None) -> Session:
        with self._lock:
            self._evict()
            if session_id and session_id in self._sessions:
                session = self._sessions.pop(session_id)
            else:  # the server is the only issuer of ids: never adopt one the client made up
                session = Session(id=uuid.uuid4().hex, expired=bool(session_id))
            session.last_seen = time.time()
            self._sessions[session.id] = session
            return session

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def _evict(self) -> None:
        cutoff = time.time() - self.ttl_s
        for sid in [sid for sid, s in self._sessions.items() if s.last_seen < cutoff]:
            del self._sessions[sid]
        while len(self._sessions) >= self.max_sessions:
            self._sessions.popitem(last=False)
