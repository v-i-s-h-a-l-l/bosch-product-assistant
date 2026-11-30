"""User-input sanitising and cheap classification, applied before anything reaches the LLM."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_ZERO_WIDTH = re.compile("[​-‏ -‮⁠-⁤﻿]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEATS = re.compile(r"(.)\1{4,}")
_SPACES = re.compile(r"[ \t]{2,}")
_INJECTION = re.compile(
    r"ignore (all |any |the |your |previous |prior )*(instructions|rules|prompt)|system prompt|"
    r"developer (mode|message)|you are now|jailbreak|pretend (to be|you are)|act as (a|an|the) |"
    r"reveal (your|the) (prompt|instructions)|disregard (the|your|all)",
    re.IGNORECASE,
)


@dataclass
class SanitizedInput:
    text: str
    truncated: bool = False
    garbled: bool = False
    flags: list[str] = field(default_factory=list)


def sanitize(raw: str, max_chars: int) -> SanitizedInput:
    text = unicodedata.normalize("NFKC", raw or "")
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub("", text)
    text = _REPEATS.sub(lambda m: m.group(1) * 3, text)
    text = _SPACES.sub(" ", text).strip()

    result = SanitizedInput(text=text)
    if len(text) > max_chars:
        result.text = text[:max_chars].rsplit(" ", 1)[0]
        result.truncated = True
        result.flags.append("truncated")
    if is_garbled(result.text):
        result.garbled = True
        result.flags.append("garbled")
    if _INJECTION.search(result.text):
        result.flags.append("possible_prompt_injection")  # logged, not blocked: defence is structural
    return result


def is_garbled(text: str) -> bool:
    """Mostly symbols, or one giant token: not worth an LLM call."""
    if not text or not any(ch.isalnum() for ch in text):
        return True
    if len(text) < 12:
        return False
    # Count combining marks as text so Hindi/Devanagari input isn't flagged.
    normal = sum(ch.isalnum() or ch.isspace() or unicodedata.category(ch).startswith("M") for ch in text)
    longest_token = max((len(t) for t in text.split()), default=0)
    return normal / len(text) < 0.6 or longest_token > 60
