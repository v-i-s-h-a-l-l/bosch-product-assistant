"""PII redaction before text reaches the LLM or the logs.

Catalog identifiers are protected first: SKUs are 10 digits (phone-number shaped) and UPCs are
12 digits, so a naive phone/card regex would destroy legitimate product lookups (N6).
Names are not detected; that needs an NER model (e.g. Presidio) and is out of scope here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")),
    ("ADDRESS", re.compile(
        r"\b\d{1,6}\s+(?:[A-Za-z]+\s){1,3}(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|"
        r"drive|dr|court|ct|way|place|pl)\b\.?", re.IGNORECASE)),
)


@dataclass
class RedactionResult:
    text: str
    found: list[str] = field(default_factory=list)


def luhn_valid(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def redact(text: str, is_catalog_id: Callable[[str], bool]) -> RedactionResult:
    result = RedactionResult(text=text)

    for label, pattern in _PATTERNS:
        def replace(match: re.Match[str], label: str = label) -> str:
            value = match.group(0)
            digits = re.sub(r"\D", "", value)
            if digits and is_catalog_id(digits):
                return value
            if label == "CARD" and not luhn_valid(digits):
                return value
            result.found.append(label)
            return f"[{label}]"
        result.text = pattern.sub(replace, result.text)
    return result
