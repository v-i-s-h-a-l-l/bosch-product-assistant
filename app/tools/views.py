"""Product -> compact JSON views. All lifecycle and missing-data wording is decided here,
deterministically, so the LLM never has to do date arithmetic or guess what's absent."""

from __future__ import annotations

from datetime import date
from typing import Any

from app.catalog.models import ACTIVE, COMING_SOON, DISCONTINUED, OUT_OF_STOCK, Product

# Fields a shopper may ask about; reported explicitly when empty (missing ≠ no).
_OPTIONAL_FIELDS = {
    "long_description": "long description",
    "key_features": "key features",
    "dimensions_in": "dimensions",
    "weight_lbs": "weight",
    "avg_rating": "rating / reviews",
    "specs": "technical specs",
    "compatible_with": "compatibility list",
    "warranty": "warranty",
    "certifications": "certifications",
}


def _compact(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if v not in (None, "", [], (), {})}


def status_note(p: Product, today: date) -> str | None:
    if p.status == ACTIVE:
        return None
    if p.status == DISCONTINUED:
        note = f"Discontinued ({p.discontinued_date})." if p.discontinued_date else "Discontinued."
        if p.replacement_model:
            return note + f" Official replacement listed: {p.replacement_model}."
        return note + " No direct replacement is listed in the catalog."
    if p.status == COMING_SOON:
        if p.launch_date and date.fromisoformat(p.launch_date) < today:
            return (f"Listed as Coming Soon with launch date {p.launch_date}, which has already passed "
                    f"(today is {today.isoformat()}). This listing may be out of date; check the product page.")
        return f"Coming Soon; listed launch date {p.launch_date}."
    if p.status == OUT_OF_STOCK:
        return f"Temporarily out of stock according to the catalog (record updated {p.last_updated})."
    return p.status


def missing_fields(p: Product) -> list[str]:
    return [label for attr, label in _OPTIONAL_FIELDS.items() if not getattr(p, attr)]


def retailer_view(p: Product) -> dict[str, Any]:
    note = "Retailers listed in the catalog; no live stock or store prices are available."
    if p.status in (DISCONTINUED, COMING_SOON):
        note = (f"Retailers listed for this product line. Because the status is '{p.status}', "
                "do not suggest it can be bought there now. No live stock data.")
    return {"listed_retailers": list(p.available_at), "retailer_note": note}


def card(p: Product, today: date) -> dict[str, Any]:
    """Small view for lists (~60 tokens)."""
    return _compact({
        "model_number": p.model_number,
        "name": p.product_name,
        "brand": p.brand,
        "type": p.product_type,
        "status": p.status,
        "status_note": status_note(p, today),
        "msrp_usd": p.msrp_usd,
        "platform": p.battery_platform,
        "motor": p.motor_type,
        "tier": p.tier,
        "kit": p.kit_type,
        "rating": p.avg_rating,
        "reviews": p.review_count,
        "url": p.product_url,
    })


def mini_card(p: Product, today: date) -> dict[str, Any]:
    """Leaner view for secondary products (alternatives, suggestions)."""
    return _compact({
        "model_number": p.model_number,
        "name": p.product_name,
        "status": p.status,
        "status_note": status_note(p, today),
        "msrp_usd": p.msrp_usd,
        "platform": p.battery_platform,
        "kit": p.kit_type,
        "url": p.product_url,
    })


def detail(p: Product, today: date) -> dict[str, Any]:
    """Full view for a single product. Every attribute a shopper may ask about is included:
    dropping a field would turn an answerable question into a wrong 'not listed'."""
    view = card(p, today)
    view.update(_compact({
        "sku": p.sku,
        "upc": p.upc,
        "category": p.category,
        "product_line": p.product_line,
        "short_description": p.short_description,
        "long_description": p.long_description,
        "key_features": list(p.key_features),
        "whats_in_the_box": list(p.whats_in_the_box),
        "power_source": p.power_source,
        "voltage_v": p.voltage_v,
        "battery_included": p.battery_included,
        "weight_lbs": p.weight_lbs,
        "dimensions_in": p.dimensions_in,
        "technical_specs": {k: v for k, v in p.specs.items() if k not in ("tier", "kit_type")},
        "compatible_with": list(p.compatible_with),
        "connectivity": p.connectivity,
        "warranty": p.warranty,
        "certifications": p.certifications,
        "country_of_origin": p.country_of_origin,
        "launch_date": p.launch_date,
        "catalog_info_as_of": p.last_updated,
        "not_listed_in_catalog": missing_fields(p),
    }))
    view.update(retailer_view(p))
    return view


def variant_row(p: Product, today: date, base_price: float | None = None,
                with_contents: bool = True) -> dict[str, Any]:
    row = _compact({
        "model_number": p.model_number,
        "variant": p.variant_label,
        "tier": p.tier,
        "msrp_usd": p.msrp_usd,
        "status": p.status,
        "status_note": status_note(p, today),
        "whats_in_the_box": list(p.whats_in_the_box) if with_contents else None,
    })
    if base_price is not None and p.msrp_usd != base_price:
        row["vs_tool_only_usd"] = round(p.msrp_usd - base_price, 2)
    return row


def replacement_diffs(old: Product, new: Product) -> list[str]:
    """Plain-language differences a buyer must know before accepting a replacement (N2)."""
    diffs = []
    if old.battery_platform != new.battery_platform:
        diffs.append(f"Different battery platform: {old.battery_platform or 'none'} → "
                     f"{new.battery_platform or 'none'}. Existing batteries may not fit.")
    if (old.kit_type or "") != (new.kit_type or ""):
        diffs.append(f"Different contents: '{old.kit_type or old.variant_label}' → "
                     f"'{new.kit_type or new.variant_label}'.")
    if old.tier != new.tier and old.tier and new.tier:
        diffs.append(f"Different tier: {old.tier} → {new.tier}.")
    delta = round(new.msrp_usd - old.msrp_usd, 2)
    if delta:
        diffs.append(f"MSRP {'higher' if delta > 0 else 'lower'} by ${abs(delta):,.2f} "
                     f"(${old.msrp_usd:,.2f} → ${new.msrp_usd:,.2f}).")
    return diffs
