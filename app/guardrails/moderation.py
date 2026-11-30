"""Content moderation for abusive or harmful user messages (OpenAI moderation endpoint, free).

Runs on the PII-redacted text, before the LLM. Fails open: if the endpoint is slow or down the
chat keeps working (the model's own safety behaviour still applies) and the trace records it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

import openai

log = logging.getLogger(__name__)

MODERATION_MODEL = "omni-moderation-latest"
_TIMEOUT_S = 3.0

SELF_HARM_REPLY = (
    "I'm really sorry you're going through this. I'm only a product assistant, but you don't have "
    "to handle it alone. In the US you can call or text **988** (Suicide & Crisis Lifeline) at any "
    "time, or call **911** if you're in immediate danger."
)
ABUSE_REPLY = (
    "I can't help with that message. I'm here for questions about Bosch, Dremel, RotoZip and "
    "CST/berger products. What can I help you find?"
)
# Categories that are blocked. Plain "illicit" is left to the scope rules in the prompt, so that
# ordinary jobsite wording ("cut through a lock I lost the key to") isn't rejected outright.
_BLOCKED_PREFIXES = ("harassment", "hate", "sexual", "violence", "illicit/violent")


@dataclass
class ModerationResult:
    categories: list[str] = field(default_factory=list)
    available: bool = True

    @property
    def self_harm(self) -> bool:
        return any(c.startswith("self-harm") for c in self.categories)

    @property
    def blocked(self) -> bool:
        return self.self_harm or any(c.startswith(_BLOCKED_PREFIXES) for c in self.categories)

    @property
    def reply(self) -> str:
        return SELF_HARM_REPLY if self.self_harm else ABUSE_REPLY


class Moderator(Protocol):
    def check(self, text: str) -> ModerationResult: ...


class OpenAIModerator:
    def __init__(self, client: openai.OpenAI):
        self.client = client

    def check(self, text: str) -> ModerationResult:
        try:
            response = self.client.moderations.create(model=MODERATION_MODEL, input=text,
                                                      timeout=_TIMEOUT_S)
            result = response.results[0]
            if not result.flagged:
                return ModerationResult()
            flags = result.categories.model_dump(by_alias=True)
            return ModerationResult(sorted(name for name, on in flags.items() if on))
        except Exception as exc:  # fail open
            log.warning("Moderation unavailable (%s); continuing", type(exc).__name__)
            return ModerationResult(available=False)
