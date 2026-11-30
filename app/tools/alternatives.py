"""get_alternatives: official replacement -> same-family Active variants -> similar products (D7, N2, N5)."""

from __future__ import annotations

from app.catalog.models import ACTIVE, Product
from app.tools.context import ToolContext, ToolInputError, ToolResult
from app.tools.resolve import resolve
from app.tools.schemas import GetAlternativesArgs
from app.tools.views import card, mini_card, replacement_diffs, retailer_view, status_note


def get_alternatives(ctx: ToolContext, args: GetAlternativesArgs) -> ToolResult:
    res = resolve(ctx.catalog, ctx.retriever, args.model)
    if not res.single:
        raise ToolInputError(f"'{args.model}' does not identify a single product; use lookup_product first.",
                             candidates=[p.model_number for p in res.products[:8]])
    p = res.single
    surfaced = [p]
    data: dict = {
        "product": {**card(p, ctx.today), **retailer_view(p)},
        "status_note": status_note(p, ctx.today) or "Active: no alternative needed.",
    }

    replacement = ctx.catalog.get(p.replacement_model) if p.replacement_model else None
    if replacement:
        data["official_replacement"] = {**card(replacement, ctx.today),
                                        "differences_vs_original": replacement_diffs(p, replacement)}
        surfaced.append(replacement)

    siblings = [s for s in ctx.catalog.family_of(p) if s is not p and s.status == ACTIVE]
    if siblings:
        data["same_family_active_variants"] = [
            {**mini_card(s, ctx.today), "differences_vs_original": replacement_diffs(p, s)} for s in siblings[:3]]
        surfaced.extend(siblings[:3])

    similar = _similar(ctx, p, exclude={s.sku for s in surfaced}, limit=args.limit)
    if similar:
        data["similar_active_products"] = [mini_card(s, ctx.today) for s in similar]
        data["similar_note"] = "Similar products, NOT official replacements. Say so."
        surfaced.extend(similar)
    if not replacement:
        data["replacement_note"] = "No official replacement is listed in the catalog."
    return ToolResult(data, surfaced)


def _similar(ctx: ToolContext, p: Product, exclude: set[str], limit: int) -> list[Product]:
    """Active products of the same type, preferring the same platform and nearest price; one per family."""
    candidates = [c for c in ctx.catalog.products
                  if c.status == ACTIVE and c.product_type == p.product_type
                  and c.family_id != p.family_id and c.sku not in exclude]
    candidates.sort(key=lambda c: (c.battery_platform != p.battery_platform,
                                   (c.kit_type or "") != (p.kit_type or ""),
                                   abs(c.msrp_usd - p.msrp_usd)))
    chosen, families = [], set()
    for c in candidates:
        if c.family_id not in families:
            chosen.append(c)
            families.add(c.family_id)
        if len(chosen) == limit:
            break
    return chosen
