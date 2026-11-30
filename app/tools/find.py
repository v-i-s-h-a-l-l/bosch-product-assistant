"""find_products: hybrid search + structured filters + family grouping + facets."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean
from typing import Callable

from rapidfuzz import fuzz

from app.catalog.models import ACTIVE, DISCONTINUED, Product
from app.catalog.normalize import format_inches, mm_to_inches
from app.tools.context import ToolContext, ToolInputError, ToolResult
from app.tools.schemas import FindProductsArgs, ProductFilters, SpecFilter
from app.tools.views import card

_STATUS_WEIGHT = {ACTIVE: 1.0, "Temporarily Out of Stock": 0.75, "Coming Soon": 0.7, DISCONTINUED: 0.4}
_BAYES_PRIOR_REVIEWS = 20
_FACET_FIELDS = ("product_type", "brand", "battery_platform", "tier", "status")
_PRICE_BANDS = ((0, 50), (50, 150), (150, 300), (300, 10_000))
_EQ_TOLERANCE_IN = 1 / 64


def find_products(ctx: ToolContext, args: FindProductsArgs) -> ToolResult:
    catalog = ctx.catalog
    notes: list[str] = []
    relevance: dict[str, float] = {}

    if args.query:
        relevance, analysis = ctx.retriever.search(args.query)
        if analysis.corrections:
            notes.append("Interpreted " + ", ".join(f"'{a}' as '{b}'" for a, b in analysis.corrections.items()))
        pool = [catalog.by_sku[sku] for sku in relevance]
    else:
        pool = catalog.products

    predicates, status_filter = _build_predicates(ctx, args.filters, notes)
    matched = [p for p in pool if all(pred(p) for pred in predicates)]

    if args.query and not matched:
        relaxed = [p for p in catalog.products if all(pred(p) for pred in predicates)]
        if relaxed and len(predicates) > 1:
            notes.append(f"No keyword matches for '{args.query}' within the filters; showing filter matches only.")
            matched, relevance = relaxed, {}

    excluded = 0
    if status_filter is None:
        excluded = sum(p.status == DISCONTINUED for p in matched)
        matched = [p for p in matched if p.status != DISCONTINUED]
    elif status_filter:
        matched = [p for p in matched if p.status in status_filter]

    ranked = _rank(matched, args, relevance, notes)
    families: dict[str, list[Product]] = defaultdict(list)
    for p in ranked:
        families[p.family_id].append(p)

    spec_keys = [f.key for f in args.filters.spec_filters]
    if args.sort_spec_key:
        spec_keys.append(args.sort_spec_key)
    results, surfaced = [], []
    for members in list(families.values())[: args.limit]:
        lead = members[0]
        entry = card(lead, ctx.today)
        values = {key: lead.specs[key] for key in spec_keys if key in lead.specs}
        if values:
            entry["specs"] = values
        if len(members) > 1:
            prices = sorted(p.msrp_usd for p in members)
            entry["matching_variants"] = len(members)
            entry["variant_msrp_range_usd"] = [prices[0], prices[-1]]
            entry["variant_statuses"] = dict(Counter(p.status for p in members))
        results.append(entry)
        surfaced.extend(members)

    data = {
        "total_products": len(matched),
        "total_families": len(families),
        "showing": len(results),
        "results": results,
    }
    if len(families) > args.limit:
        data["facets"] = _facets(matched)
        data["note"] = "More matches than shown: summarise using facets and offer to narrow down."
    if excluded:
        data["excluded_discontinued"] = excluded
    if notes:
        data["notes"] = notes
    if not matched:
        data["note"] = "No products match. Say so, and suggest relaxing a filter."
    return ToolResult(data, surfaced)


# ---- filtering ----------------------------------------------------------------------------

def _build_predicates(ctx: ToolContext, f: ProductFilters, notes: list[str]
                      ) -> tuple[list[Callable[[Product], bool]], set[str] | None]:
    preds: list[Callable[[Product], bool]] = []
    add = preds.append

    if f.category:
        add(lambda p: p.category == f.category)
    if f.product_type:
        types = resolve_product_types(ctx.catalog.product_types, f.product_type)
        if not types:
            raise ToolInputError(f"Unknown product_type '{f.product_type}'.",
                                 did_you_mean=_closest(ctx.catalog.product_types, f.product_type))
        if types != [f.product_type]:
            notes.append(f"product_type '{f.product_type}' matched: {', '.join(types[:8])}")
        add(lambda p: p.product_type in types)
    if f.brand:
        add(lambda p: p.brand == f.brand)
    if f.battery_platform:
        add(lambda p: bool(p.battery_platform) and f.battery_platform in p.battery_platform)
    if f.power_type:
        add(lambda p: p.power_type == f.power_type)
    if f.motor_type:
        add(lambda p: p.motor_type == f.motor_type)
    if f.tier:
        add(lambda p: p.tier == f.tier)
    if f.kit == "tool_only":
        add(lambda p: (p.kit_type or "").startswith("Bare tool"))
    elif f.kit == "with_batteries":
        add(lambda p: (p.kit_type or "").startswith("Kit with") or
            (p.battery_included is True and p.category != "Batteries & Chargers"))
    if f.bluetooth is not None:
        add(lambda p: p.bluetooth == f.bluetooth)
    if f.min_price is not None:
        add(lambda p: p.msrp_usd >= f.min_price)
    if f.max_price is not None:
        add(lambda p: p.msrp_usd <= f.max_price)
    if f.min_rating is not None:
        add(lambda p: p.avg_rating is not None and p.avg_rating >= f.min_rating)
    if f.compatible_with:
        needle = f.compatible_with.lower()
        add(lambda p: any(needle in entry.lower() for entry in p.compatible_with))
    for spec in f.spec_filters:
        add(_spec_predicate(ctx, spec, notes))

    status_filter = set(f.statuses) if f.statuses else None
    return preds, status_filter


def resolve_product_types(known: list[str], wanted: str) -> list[str]:
    """'impact driver' -> ['Impact Driver']; 'rotary hammer' -> SDS-plus and SDS-max variants."""
    w = wanted.lower().strip().rstrip("s")
    if w == "line laser":  # a family of types, although one product is typed exactly "Line Laser"
        return [t for t in known if "line" in t.lower() and "laser" in t.lower()]
    exact = [t for t in known if t.lower() == wanted.lower()]
    if exact:
        return exact
    contains = [t for t in known if w in t.lower()]
    if contains:
        return contains
    return [t for t in known if fuzz.ratio(w, t.lower()) >= 85]


def _closest(options: list[str], value: str, n: int = 5) -> list[str]:
    return sorted(options, key=lambda o: fuzz.WRatio(value, o), reverse=True)[:n]


def _spec_predicate(ctx: ToolContext, spec: SpecFilter, notes: list[str]) -> Callable[[Product], bool]:
    known_keys = {k for p in ctx.catalog.products for k in p.specs}
    if spec.key not in known_keys:
        raise ToolInputError(f"Unknown spec key '{spec.key}'.", did_you_mean=_closest(sorted(known_keys), spec.key))

    value = spec.value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and spec.unit in ("mm", "m"):
        converted = mm_to_inches(value) if spec.unit == "mm" else value * 3.28084
        unit_out = "in" if spec.unit == "mm" else "ft"
        pretty = f" (≈{format_inches(converted)} in.)" if spec.unit == "mm" else ""
        notes.append(f"Converted {value:g} {spec.unit} = {converted:.3f} {unit_out}{pretty}")
        value = converted

    if isinstance(value, bool) or isinstance(value, str):
        target = str(value).lower()

        def text_match(p: Product) -> bool:
            actual = p.specs.get(spec.key)
            if actual is None:
                return False
            actual_text = str(actual).lower()
            return target in actual_text if spec.op == "contains" else actual_text == target
        return text_match

    number = float(value)

    def numeric_match(p: Product) -> bool:
        rng = p.spec_ranges.get(spec.key)
        if rng is None:
            return False
        low, high = rng
        return {
            "gt": high > number, "gte": high >= number,
            "lt": low < number, "lte": low <= number,
            "eq": low - _EQ_TOLERANCE_IN <= number <= high + _EQ_TOLERANCE_IN,
            "contains": low <= number <= high,
        }[spec.op]
    return numeric_match


# ---- ranking ------------------------------------------------------------------------------

def _rank(products: list[Product], args: FindProductsArgs, relevance: dict[str, float],
          notes: list[str]) -> list[Product]:
    sort = args.sort
    if sort == "price_asc":
        return sorted(products, key=lambda p: p.msrp_usd)
    if sort == "price_desc":
        return sorted(products, key=lambda p: -p.msrp_usd)
    if sort == "weight_asc":
        return sorted(products, key=lambda p: (p.weight_lbs is None, p.weight_lbs or 0))
    if sort in ("spec_desc", "spec_asc"):
        key = args.sort_spec_key
        if not key:
            raise ToolInputError("sort_spec_key is required for spec sorting.")
        with_spec = [p for p in products if key in p.spec_ranges]
        without = len(products) - len(with_spec)
        if without:
            notes.append(f"{without} matching products don't list '{key}' and are ranked last.")
        ordered = sorted(with_spec, key=lambda p: p.spec_ranges[key][1], reverse=sort == "spec_desc")
        return ordered + [p for p in products if key not in p.spec_ranges]
    prior = _population_mean(products)
    if sort == "rating":
        notes.append("Ranked by review-weighted rating (Bayesian average) so a few 5-star reviews "
                     "don't outrank hundreds of 4.7s.")
        return sorted(products, key=lambda p: -_bayesian_rating(p, prior))
    if relevance:
        return sorted(products, key=lambda p: -relevance.get(p.sku, 0.0) * _STATUS_WEIGHT.get(p.status, 0.5))
    return sorted(products, key=lambda p: (-_STATUS_WEIGHT.get(p.status, 0.5), -_bayesian_rating(p, prior)))


def _bayesian_rating(p: Product, prior: float) -> float:
    if p.avg_rating is None:
        return 0.0
    votes = p.review_count or 0
    m = _BAYES_PRIOR_REVIEWS
    return (votes / (votes + m)) * p.avg_rating + (m / (votes + m)) * prior


def _population_mean(population: list[Product]) -> float:
    ratings = [p.avg_rating for p in population if p.avg_rating is not None]
    return mean(ratings) if ratings else 4.5


def _facets(products: list[Product]) -> dict:
    facets = {}
    for field in _FACET_FIELDS:
        counts = Counter(getattr(p, field) for p in products if getattr(p, field))
        if len(counts) > 1 or field == "product_type":
            facets[field] = dict(counts.most_common(8))
    facets["msrp_bands_usd"] = {f"{lo}-{hi}" if hi < 10_000 else f"{lo}+": n for lo, hi in _PRICE_BANDS
                                if (n := sum(lo <= p.msrp_usd < hi for p in products))}
    warranties = Counter(p.warranty for p in products if p.warranty)
    if 0 < len(warranties) <= 4:
        facets["warranty"] = dict(warranties)
    return facets
