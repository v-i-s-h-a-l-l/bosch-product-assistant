"""get_variants (kit vs tool-only, D6) and compare_products (side-by-side with computed deltas)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.catalog.models import Product
from app.tools.context import ToolContext, ToolInputError, ToolResult
from app.tools.lookup import family_overview
from app.tools.resolve import resolve
from app.tools.schemas import CompareProductsArgs, GetVariantsArgs
from app.tools.views import card

_MAX_SPEC_ROWS = 14
NOT_LISTED = "not listed"


def get_variants(ctx: ToolContext, args: GetVariantsArgs) -> ToolResult:
    res = resolve(ctx.catalog, ctx.retriever, args.model)
    if res.single:
        anchor = res.single
        products = list(ctx.catalog.family_of(anchor))
        for related in ctx.catalog.related_families(anchor):
            products.extend(ctx.catalog.families[related])
    elif res.match_type == "family":
        products = res.products
    else:
        raise ToolInputError(f"'{args.model}' is not a known model or family; use lookup_product first.")
    if len(products) == 1:
        return ToolResult({"note": f"{products[0].model_number} has no other variants in the catalog.",
                           "product": card(products[0], ctx.today)}, products)
    return family_overview(ctx, products, args.model, "family")


def compare_products(ctx: ToolContext, args: CompareProductsArgs) -> ToolResult:
    products: list[Product] = []
    for model in dict.fromkeys(args.models):
        res = resolve(ctx.catalog, ctx.retriever, model)
        if not res.single:
            options = [p.model_number for p in res.products[:8]]
            raise ToolInputError(f"'{model}' does not identify a single product.", candidates=options)
        products.append(res.single)
    if len(products) < 2:
        raise ToolInputError("Need at least two different products to compare.")

    rows: dict[str, dict[str, Any]] = {}

    def row(label: str, getter) -> None:
        rows[label] = {p.model_number: _or_missing(getter(p)) for p in products}

    row("msrp_usd", lambda p: p.msrp_usd)
    row("status", lambda p: p.status)
    row("type", lambda p: p.product_type)
    row("platform", lambda p: p.battery_platform)
    row("motor", lambda p: p.motor_type)
    row("tier", lambda p: p.tier)
    row("kit", lambda p: p.kit_type)
    row("weight_lbs", lambda p: p.weight_lbs)
    row("dimensions_in", lambda p: p.dimensions_in)
    row("rating", lambda p: f"{p.avg_rating} ({p.review_count} reviews)" if p.avg_rating else None)
    row("warranty", lambda p: p.warranty)
    key_counts = Counter(k for p in products for k in p.specs if k not in ("tier", "kit_type"))
    for key, _ in key_counts.most_common(_MAX_SPEC_ROWS):
        row(key, lambda p, k=key: p.specs.get(k))

    differing = [label for label, values in rows.items() if len({str(v) for v in values.values()}) > 1]
    return ToolResult({
        "products": [card(p, ctx.today) for p in products],
        "comparison": rows,
        "attributes_that_differ": differing,
        "computed": _computed(products),
    }, products)


def _or_missing(value: Any) -> Any:
    return NOT_LISTED if value in (None, "", [], {}) else value


def _computed(products: list[Product]) -> dict[str, Any]:
    by_price = sorted(products, key=lambda p: p.msrp_usd)
    result: dict[str, Any] = {
        "cheapest": by_price[0].model_number,
        "msrp_difference_usd": round(by_price[-1].msrp_usd - by_price[0].msrp_usd, 2),
    }
    weighed = [p for p in products if p.weight_lbs]
    if len(weighed) >= 2:
        lightest = min(weighed, key=lambda p: p.weight_lbs)
        heaviest = max(weighed, key=lambda p: p.weight_lbs)
        result["lightest"] = lightest.model_number
        result["weight_difference_lbs"] = round(heaviest.weight_lbs - lightest.weight_lbs, 2)
    for key in ("max_torque_in_lbs", "no_load_speed_rpm", "impacts_per_min", "capacity_ah", "watt_hours"):
        listed = [p for p in products if key in p.spec_ranges]
        if len(listed) >= 2:
            result[f"highest_{key}"] = max(listed, key=lambda p: p.spec_ranges[key][1]).model_number
    return result
