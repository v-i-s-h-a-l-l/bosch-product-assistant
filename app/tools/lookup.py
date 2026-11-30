"""lookup_product: exact identification, with everything a follow-up is likely to need
(replacement, sibling variants) bundled in, to save LLM round trips."""

from __future__ import annotations

from collections import defaultdict

from app.catalog.models import DISCONTINUED, Product
from app.tools.context import ToolContext, ToolResult
from app.tools.resolve import resolve
from app.tools.schemas import LookupProductArgs
from app.tools.views import card, detail, mini_card, replacement_diffs, variant_row

_MAX_SIBLINGS = 6


def lookup_product(ctx: ToolContext, args: LookupProductArgs) -> ToolResult:
    res = resolve(ctx.catalog, ctx.retriever, args.identifier)

    if res.match_type == "upc" and len(res.products) > 1:
        return ToolResult({
            "match_type": "upc_shared",
            "note": f"UPC {args.identifier} is listed for {len(res.products)} different products in the "
                    "catalog (a data issue). Show both and ask which one the user means.",
            "products": [card(p, ctx.today) for p in res.products],
        }, res.products)

    if res.single:
        return product_with_context(ctx, res.single, res.match_type)

    if res.match_type in ("family", "many_families"):
        return family_overview(ctx, res.products, args.identifier, res.match_type)

    if res.match_type == "fuzzy":
        return ToolResult({
            "match_type": "no_exact_match",
            "note": f"No product with identifier '{args.identifier}'. Closest model numbers below; "
                    "confirm with the user before answering about any of them.",
            "did_you_mean": [mini_card(p, ctx.today) for p in res.products],
        }, res.products)

    if res.match_type == "name_search":
        return ToolResult({
            "match_type": "name_search",
            "note": f"'{args.identifier}' is not a model number; these products match it by name.",
            "candidates": [mini_card(p, ctx.today) for p in res.products],
        }, res.products)

    return ToolResult({
        "match_type": "none",
        "note": f"No product matching '{args.identifier}' exists in the catalog. Suggest checking the "
                "model number, or offer to search by product type.",
    })


def product_with_context(ctx: ToolContext, p: Product, match_type: str = "exact") -> ToolResult:
    data = {"match_type": match_type, "product": detail(p, ctx.today)}
    surfaced = [p]

    if p.status == DISCONTINUED and p.replacement_model:
        replacement = ctx.catalog.get(p.replacement_model)
        if replacement:
            data["official_replacement"] = {
                **card(replacement, ctx.today),
                "differences_vs_original": replacement_diffs(p, replacement),
            }
            surfaced.append(replacement)

    siblings = [s for s in ctx.catalog.family_of(p) if s is not p]
    if siblings:
        base = _tool_only_price(ctx.catalog.family_of(p))
        # Contents are omitted here to save tokens; get_variants returns them when needed.
        data["same_family_variants"] = [variant_row(s, ctx.today, base, with_contents=False)
                                        for s in siblings[:_MAX_SIBLINGS]]
        if len(siblings) > _MAX_SIBLINGS:
            data["more_variants"] = len(siblings) - _MAX_SIBLINGS
        surfaced.extend(siblings[:_MAX_SIBLINGS])
    return ToolResult(data, surfaced)


def family_overview(ctx: ToolContext, products: list[Product], identifier: str, match_type: str) -> ToolResult:
    grouped: dict[str, list[Product]] = defaultdict(list)
    for p in products:
        grouped[p.family_id].append(p)

    if match_type == "many_families":
        return ToolResult({
            "match_type": "many_families",
            "note": f"'{identifier}' matches {len(grouped)} product families. Ask which one, offering a few.",
            "families": [{"family": fid, "name": members[0].family_name, "variants": len(members),
                          "msrp_range_usd": [members[0].msrp_usd, members[-1].msrp_usd]}
                         for fid, members in list(grouped.items())[:10]],
        }, [])

    families = []
    for fid, members in grouped.items():
        members = sorted(members, key=lambda p: p.msrp_usd)
        base = _tool_only_price(members)
        families.append({
            "family": fid,
            "name": members[0].family_name,
            "tier": members[0].tier,
            "variants": [{**variant_row(p, ctx.today, base), "listed_retailers": list(p.available_at)}
                         for p in members],
        })
    if len(families) == 1:
        note = (f"'{identifier}' is a product family with {len(products)} variants whose prices and "
                "statuses differ. Do not pick one silently: show the options or ask which one.")
    else:
        note = (f"'{identifier}' matches {len(families)} product groups ({len(products)} products) with "
                "different prices and statuses. Do not pick one silently: show the options or ask which one.")
    return ToolResult({"match_type": "family", "note": note, "families": families,
                       "retailer_note": "Listed retailers only, no live stock. Don't suggest buying "
                                        "Discontinued or Coming Soon variants there."}, products)


def _tool_only_price(members: list[Product]) -> float | None:
    bare = [p.msrp_usd for p in members if p.kit_type == "Bare tool"]
    return min(bare) if bare else None
