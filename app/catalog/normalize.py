"""Pure normalisation and parsing helpers (no I/O). Covers data quirks D2, D9, D10 and N8."""

from __future__ import annotations

import re
from typing import Any

MM_PER_INCH = 25.4

_NON_ALNUM = re.compile(r"[^A-Z0-9]")
_TRAILING_PAREN = re.compile(r"\s*\([^)]*\)\s*$")
_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_PLAIN_NUMBER = re.compile(rf"{_NUMBER}")
_FRACTION = re.compile(r"(?:(\d+)[- ])?(\d+)/(\d+)")
_RANGE_SET = re.compile(rf"{_NUMBER}\s*[-–]\s*{_NUMBER}(?:\s*/\s*{_NUMBER}\s*[-–]\s*{_NUMBER})*")
_SLASH_SET = re.compile(rf"{_NUMBER}(?:\s*/\s*{_NUMBER})+")
_NUMBERS = re.compile(_NUMBER)


def normalize_model(text: str) -> str:
    """Canonical form for identifier matching: upper-case alphanumerics only.

    `gsr18v535cn`, `GSR18V 535CN` and `GSR18V-535CN` all map to `GSR18V535CN`.
    """
    return _NON_ALNUM.sub("", text.upper())


def split_pipe(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split("|") if part.strip())


def to_float(value: str) -> float | None:
    value = value.strip()
    return float(value) if value else None


def to_int(value: str) -> int | None:
    value = value.strip()
    return int(float(value)) if value else None


def yes_no(value: str) -> bool | None:
    value = value.strip().lower()
    return {"yes": True, "no": False}.get(value)


def parse_fraction(text: str) -> float | None:
    """'3-1/2' -> 3.5, '1/2' -> 0.5, '5/8 (20 mm)' -> 0.625. None if not a fraction."""
    match = _FRACTION.fullmatch(_TRAILING_PAREN.sub("", text.strip()))
    if not match:
        return None
    whole, num, den = match.groups()
    if int(den) == 0:
        return None
    return (int(whole) if whole else 0) + int(num) / int(den)


def parse_measure(value: Any) -> tuple[float, float] | None:
    """Numeric (min, max) reading of a spec value, or None when it isn't numeric.

    Handles ints/floats, fractions ('1-3/8'), and speed ranges such as '0-450/0-1750'
    (min 0, max 1750). Strings that merely contain digits ('IP54', '±1/8 in. at 30 ft.')
    are deliberately not treated as numbers.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value), float(value)
    if not isinstance(value, str):
        return None
    text = _TRAILING_PAREN.sub("", value.strip())
    if _PLAIN_NUMBER.fullmatch(text):
        number = float(text.replace(",", ""))
        return number, number
    fraction = parse_fraction(text)
    if fraction is not None:
        return fraction, fraction
    if _RANGE_SET.fullmatch(text) or _SLASH_SET.fullmatch(text):
        numbers = [float(n.replace(",", "")) for n in _NUMBERS.findall(text)]
        return min(numbers), max(numbers)
    return None


_POWER_TYPES = {
    "cordless": "cordless",
    "battery": "cordless",
    "integrated li-ion": "cordless",
    "corded": "corded",
    "corded (120v ac)": "corded",
    "aa batteries": "disposable-batteries",
    "aaa batteries": "disposable-batteries",
    "manual": "manual",
    "non-powered": "non-powered",
}


def normalize_power_type(power_source: str) -> str:
    """Collapse the 9 raw power_source spellings into 5 filterable values (D9)."""
    return _POWER_TYPES.get(power_source.strip().lower(), "other")


_PRODUCT_TYPE_FIXES = {"mm": "Hose"}


def normalize_product_type(product_type: str) -> str:
    """Fix truncated plurals ('Oscillating Accessorie') and parse artefacts ('mm') (N8)."""
    value = product_type.strip()
    if value in _PRODUCT_TYPE_FIXES:
        return _PRODUCT_TYPE_FIXES[value]
    if value.endswith("Accessorie"):
        return value[: -len("Accessorie")] + "Accessory"
    return value


def mm_to_inches(mm: float) -> float:
    return mm / MM_PER_INCH


def format_inches(inches: float) -> str:
    """Nearest 1/64-inch fraction, e.g. 0.236 -> '15/64'."""
    sixty_fourths = round(inches * 64)
    whole, rest = divmod(sixty_fourths, 64)
    if rest == 0:
        return f"{whole}"
    num, den = rest, 64
    while num % 2 == 0:
        num, den = num // 2, den // 2
    return f"{whole}-{num}/{den}" if whole else f"{num}/{den}"
