"""check_compatibility: answers only from `battery_platform` and `compatible_with` (D8)."""

from __future__ import annotations

import re

from app.catalog.families import family_base
from app.catalog.models import Product
from app.tools.context import ToolContext, ToolInputError, ToolResult
from app.tools.resolve import resolve
from app.tools.views import card
from app.tools.schemas import CheckCompatibilityArgs

COMPATIBLE = "compatible_per_catalog"
NOT_STATED = "not_stated_in_catalog"
DIFFERENT_PLATFORMS = "different_platforms_per_catalog"

_COMPETITORS = ("milwaukee", "dewalt", "makita", "ryobi", "ridgid", "metabo", "hilti", "craftsman",
                "black+decker", "black & decker", "festool", "flex", "kobalt", "ego", "hart")
_QUALIFIERS = frozenset("all major brand brands most only and more or the in with up to bosch cordless "
                        "light mode rotation".split())
_WORD = re.compile(r"[a-z0-9+]+")


def platform_groups(platform: str | None) -> set[str]:
    """'Dremel 12V / Bosch 12V Max' and 'Bosch 12V Max' share the bosch-12v group."""
    text = (platform or "").lower()
    groups = set()
    if "18v" in text:
        groups.add("bosch-18v")
    if "12v" in text:
        groups.add("bosch-12v")
    return groups


def check_compatibility(ctx: ToolContext, args: CheckCompatibilityArgs) -> ToolResult:
    item = _resolve_one(ctx, args.item)
    target = _resolve_one(ctx, args.target)

    if item and target:
        return ToolResult(_product_pair(item, target, ctx), [item, target])
    if item and not target:
        return ToolResult(_product_vs_text(item, args.target, ctx), [item])
    if target and not item:
        return ToolResult(_text_vs_product(args.item, target, ctx), [target])
    raise ToolInputError("Neither side is a catalog product; give at least one model number.")


def _resolve_one(ctx: ToolContext, identifier: str) -> Product | None:
    res = resolve(ctx.catalog, ctx.retriever, identifier)
    if res.single:
        return res.single
    if res.match_type == "family":
        # Platform is shared across a kit family. When a number also names an accessory
        # ('Dremel 8240'), a compatibility question is about the battery-powered tool.
        return next((p for p in res.products if p.battery_platform), res.products[0])
    return None


def _platform_verdict(a: Product | None, a_platform: str | None, b: Product, label_a: str) -> dict:
    ga, gb = platform_groups(a_platform), platform_groups(b.battery_platform)
    evidence = [f"{label_a} battery platform: {a_platform or 'not listed'}",
                f"{b.model_number} battery platform: {b.battery_platform or 'not listed'}"]
    if not ga or not gb:
        return {"verdict": NOT_STATED, "evidence": evidence}
    verdict = COMPATIBLE if ga & gb else DIFFERENT_PLATFORMS
    return {"verdict": verdict, "basis": "battery_platform", "evidence": evidence}


def _product_pair(item: Product, target: Product, ctx: ToolContext) -> dict:
    result: dict = {"item": card(item, ctx.today), "target": card(target, ctx.today)}
    is_power_pair = "Batteries & Chargers" in (item.category, target.category)
    if is_power_pair:
        result.update(_platform_verdict(item, item.battery_platform, target, item.model_number))
        return result

    matches = [e for e in item.compatible_with if entry_matches(e, target)]
    matches += [e for e in target.compatible_with if entry_matches(e, item)]
    if matches:
        result.update({"verdict": COMPATIBLE, "basis": "compatible_with", "matching_entries": matches})
    else:
        result.update({
            "verdict": NOT_STATED,
            "evidence": {item.model_number: list(item.compatible_with) or "no compatibility list",
                         target.model_number: list(target.compatible_with) or "no compatibility list"},
            "note": "The catalog doesn't state that these work together. Don't infer it.",
        })
    return result


def _product_vs_text(item: Product, text: str, ctx: ToolContext) -> dict:
    words = _words(text)
    matches = [e for e in item.compatible_with if _text_matches_entry(words, e)]
    result: dict = {"item": card(item, ctx.today), "target_text": text,
                    "item_fits_per_catalog": _stated_fit(item)}
    if matches:
        result.update({"verdict": COMPATIBLE, "basis": "compatible_with", "matching_entries": matches})
    else:
        result.update({"verdict": NOT_STATED,
                       "note": f"Nothing in the catalog says {item.model_number} works with '{text}'. "
                               "Say that, then what the catalog does say it fits."})
    return result


def _text_vs_product(text: str, target: Product, ctx: ToolContext) -> dict:
    lowered = text.lower()
    competitor = next((c for c in _COMPETITORS if c in lowered), None)
    result: dict = {"item_text": text, "target": card(target, ctx.today)}
    if competitor:
        result.update({"verdict": NOT_STATED,
                       "note": f"The catalog has no information on {competitor.title()} products. "
                               f"{target.model_number} is listed for: {target.battery_platform or 'no battery platform'}."})
        return result
    if platform_groups(text):
        result.update(_platform_verdict(None, text, target, f"'{text}'"))
        return result
    matches = [e for e in target.compatible_with if _text_matches_entry(_words(text), e)]
    result.update({"verdict": COMPATIBLE if matches else NOT_STATED,
                   "matching_entries": matches,
                   "target_fits_per_catalog": _stated_fit(target)})
    return result


def _stated_fit(p: Product) -> dict:
    """What the catalog says this product fits. Batteries and chargers have no compatibility list,
    but their platform and description do say it; 'no list' alone reads as 'fit unknown'."""
    if p.compatible_with:
        return {"compatible_with": list(p.compatible_with)}
    if p.battery_platform:
        return {"battery_platform": p.battery_platform, "catalog_description": p.short_description}
    return {"compatible_with": "not listed"}


# ---- matching helpers ---------------------------------------------------------------------

def _words(text: str) -> set[str]:
    return {_singular(w) for w in _WORD.findall(text.lower())}


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _core_words(entry: str) -> set[str]:
    entry = re.sub(r"\([^)]*\)", "", entry)
    return {w for w in _words(entry) if w not in _QUALIFIERS and not re.fullmatch(r"\d+(\.\d+)?|in", w)}


def entry_matches(entry: str, tool: Product) -> bool:
    """Does one `compatible_with` entry cover this tool?"""
    lowered = entry.lower()
    base = family_base(tool.family_id).lower()
    if tool.model_number.lower() in lowered or re.search(rf"\b{re.escape(base)}\b", lowered):
        return True
    if tool.battery_platform and platform_groups(entry) & platform_groups(tool.battery_platform) \
            and "battery" not in tool.product_type.lower():
        return True
    core = _core_words(entry)
    tool_words = _words(tool.product_type.replace("/", " "))
    return bool(core) and core <= tool_words


def _text_matches_entry(words: set[str], entry: str) -> bool:
    """Free text ('DeWalt jigsaw') vs an entry ('T-shank jigsaws (Bosch, DeWalt, Makita ...)')."""
    entry_words = _words(entry)
    meaningful = {w for w in words if w not in _QUALIFIERS and len(w) > 2}
    if not meaningful:
        return False
    if "major" in entry_words and "brand" in entry_words:
        # 'All major brand reciprocating saws': brand name in the text is fine; the type must match.
        meaningful = {w for w in meaningful if w not in _COMPETITORS}
    return meaningful <= entry_words
