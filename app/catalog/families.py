"""Kit-family detection (D6): many sellable SKUs share one base tool."""

from __future__ import annotations

import re

# Power-tool variant suffixes: N = tool only, NL = tool only + L-BOXX, B / B2 / B15 / B25 = kits.
# 'CP' (PROFACTOR) is part of the base, so GBH18V-100 and GBH18V-100CP are separate families.
_KIT_SUFFIX = re.compile(r"(NL|N|B\d*)$")
# Dremel kit models: '8240-2/30' = base 8240, 2 attachments / 30 accessories.
_DREMEL_KIT = re.compile(r"^([0-9A-Z]+)-[0-9A-Z]+/\d+$")
_APPAREL_SIZE = re.compile(r"-(XS|S|M|L|XL|2XL|3XL|4XL)$")
_NAME_VARIANT_TAIL = re.compile(
    r"\s+(?:Kit with .*|\(Tool Only\).*|Kit \(\d+ Attachments?.*|\(\d+ Attachments?.*)$"
)
_PAREN_TAIL = re.compile(r"\(([^)]*)\)\s*$")


# Dremel kit families get a suffix because some accessories reuse the bare number
# (accessory '8240' is a diamond wheel point; '8240-N/10' is the 8240 rotary tool).
KIT_FAMILY_SUFFIX = "-KIT"


def family_base(fid: str) -> str:
    """Family id as a user would type it ('8240-KIT' -> '8240')."""
    return fid.removesuffix(KIT_FAMILY_SUFFIX)


def family_id(model_number: str, category: str, kit_type: str | None) -> str:
    if kit_type:
        stripped = _KIT_SUFFIX.sub("", model_number)
        return stripped or model_number
    dremel = _DREMEL_KIT.match(model_number)
    if dremel:
        return dremel.group(1) + KIT_FAMILY_SUFFIX
    if category == "Jobsite Apparel":
        return _APPAREL_SIZE.sub("", model_number)
    return model_number


def family_name(fam_id: str, members: list[tuple[str, str]]) -> str:
    """Shared display name for a family from (model_number, product_name) pairs.

    'GBH18V-100N 18V Compact Brushless SDS-plus Rotary Hammer (Tool Only)'
    -> 'GBH18V-100 18V Compact Brushless SDS-plus Rotary Hammer'.
    """
    stems = []
    for model, name in members:
        if len(members) > 1 and name.startswith(model):
            name = family_base(fam_id) + name[len(model):]
        stems.append(_NAME_VARIANT_TAIL.sub("", name).strip())
    return min(stems, key=len)


def variant_label(product_name: str, category: str, specs: dict) -> str:
    if specs.get("kit_type"):
        return str(specs["kit_type"])
    if category == "Jobsite Apparel" and specs.get("size"):
        return f"Size {specs['size']}"
    paren = _PAREN_TAIL.search(product_name)
    return paren.group(1) if paren else product_name
