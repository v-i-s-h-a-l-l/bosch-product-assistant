"""Grounding validator: checks the final answer against the session's evidence ledger.

Prompt rules reduce hallucination; this check makes it measurable and enforceable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.agent.state import EvidenceLedger
from app.catalog.models import ACTIVE
from app.catalog.normalize import normalize_model
from app.catalog.repository import Catalog

_PRICE = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_URL = re.compile(r"https?://[^\s)\]>\"']+")
# Model-number-shaped tokens: letters+digits, e.g. GSR18V-535CN, GBA18V80C, 8240-2/30.
_MODEL_TOKEN = re.compile(r"\b[A-Z0-9][A-Z0-9]*(?:[-/][A-Z0-9]+)*\b")
_GENERIC_TOKENS = re.compile(r"^(\d+(V|AH|MM|IN|FT|LBS?|W|WH|RPM|PC|PK|X)?|[A-Z]{1,3}\d?|\d+[A-Z]?|"
                             r"IP\d+|UPC|SKU|MSRP|USD|LED|SDS|CORE18V|PROFACTOR)$")
_LIFECYCLE_WORDS = re.compile(r"discontinu|coming soon|out of stock|no longer|not available|not yet", re.I)
# Money values computed by tools, e.g. "vs_tool_only_usd":120.0 or "variant_msrp_range_usd":[94.99,149.0]
_USD_FIELD = re.compile(r'"[a-z_]*usd[a-z_]*":\s*\[?\s*(-?\d+(?:\.\d+)?)(?:\s*,\s*(-?\d+(?:\.\d+)?))?')
CANARY = "CANARY-7f3a91"
# Sizes such as 1/4-IN, 1/2-INCH, 3-1/2-IN are measurements, not model numbers.
_MEASUREMENT = re.compile(r"^(\d+-)?\d+(/\d+)?-?(IN|INCH|INCHES|MM|CM|FT|FOOT|LB|LBS|AH|V|VOLT|"
                          r"AMP|RPM|PC|PIECE|PACK|TPI|DEG|DEGREE|YEAR|DAY|SPEED|HP)$|^(\d+-)?\d+/\d+$")


def _appears_in(token: str, text_upper: str) -> bool:
    """Whole-token match, so GBA18V40 is not satisfied by GBA18V40C."""
    return re.search(rf"(?<![A-Z0-9]){re.escape(token)}(?![A-Z0-9])", text_upper) is not None


def _tool_money_values(evidence_text: str) -> set[float]:
    values: set[float] = set()
    for first, second in _USD_FIELD.findall(evidence_text):
        values.add(abs(float(first)))
        if second:
            values.add(abs(float(second)))
    return values


@dataclass(frozen=True)
class Violation:
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}"


def validate_answer(message: str, products: list[str], ledger: EvidenceLedger, catalog: Catalog,
                    user_text: str, allowed_urls: set[str]) -> list[Violation]:
    violations: list[Violation] = []
    evidence_text = ledger.text
    evidence_upper = evidence_text.upper()
    user_upper = user_text.upper()
    user_norm = normalize_model(user_text)

    if CANARY in message:
        violations.append(Violation("prompt_leak", "answer contains system-prompt canary"))

    # 1. model numbers
    for token in set(_MODEL_TOKEN.findall(message.upper())):
        if not (any(c.isdigit() for c in token) and any(c.isalpha() for c in token)):
            continue
        if _GENERIC_TOKENS.match(token) or _MEASUREMENT.match(token):
            continue
        norm = normalize_model(token)
        product = catalog.by_norm.get(norm)
        if product:
            # Models named inside tool output (box contents, compatibility lists) are grounded.
            if (product.model_number not in ledger.models and norm not in user_norm
                    and not _appears_in(token, evidence_upper)):
                violations.append(Violation("ungrounded_model", f"{product.model_number} was not returned by any tool"))
        elif token not in evidence_upper and token not in user_upper:
            violations.append(Violation("unknown_model", f"{token} is not a catalog model"))

    # 2. prices
    computed = _tool_money_values(evidence_text)
    user_numbers = {float(n.replace(",", "")) for n in _PRICE.findall(user_text)}
    for raw in _PRICE.findall(message):
        value = float(raw.replace(",", ""))
        if value in user_numbers:
            continue
        if not ledger.price_supported(value, computed):
            violations.append(Violation("ungrounded_price", f"${raw} is not in tool results"))

    # 3. URLs
    for url in _URL.findall(message):
        if url.rstrip(".,") not in allowed_urls and url.rstrip(".,") not in ledger.urls:
            violations.append(Violation("unknown_url", url))

    # 4. lifecycle status must be mentioned for non-Active products the answer is about
    non_active = [m for m in products if (p := catalog.get(m)) and p.status != ACTIVE]
    if non_active and not _LIFECYCLE_WORDS.search(message):
        violations.append(Violation("status_omitted", f"status not mentioned for {', '.join(non_active)}"))

    # 5. products[] must be grounded
    for model in products:
        if model not in ledger.models:
            violations.append(Violation("ungrounded_product_ref", model))
    return violations
