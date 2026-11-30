"""Identifier resolution shared by all tools (D1, D10, N1).

Order: UPC / SKU -> exact model -> kit family -> model prefix -> fuzzy model -> name search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from rapidfuzz import fuzz, process

from app.catalog.families import family_base
from app.catalog.models import Product
from app.catalog.normalize import normalize_model
from app.catalog.repository import Catalog
from app.catalog.search import Retriever

MatchType = Literal["exact", "upc", "sku", "family", "many_families", "fuzzy", "name_search", "none"]

_BRAND_PREFIX = re.compile(r"^\s*(bosch|dremel|rotozip|cst\s*/?\s*berger|cst)\b[\s-]*", re.IGNORECASE)
_MAX_PREFIX_FAMILIES = 4


@dataclass
class Resolution:
    match_type: MatchType
    products: list[Product] = field(default_factory=list)

    @property
    def single(self) -> Product | None:
        """The product if the identifier pinned down exactly one."""
        if self.match_type in ("exact", "sku", "upc") and len(self.products) == 1:
            return self.products[0]
        return None


def resolve(catalog: Catalog, retriever: Retriever, identifier: str) -> Resolution:
    raw = identifier.strip()
    compact = re.sub(r"[\s-]", "", raw)

    if compact.isdigit():
        upc_hits = catalog.by_upc.get(compact.zfill(12)) if len(compact) <= 12 else None
        if upc_hits:
            return Resolution("upc", list(upc_hits))
        if compact in catalog.by_sku:
            return Resolution("sku", [catalog.by_sku[compact]])

    for text in dict.fromkeys([raw, _BRAND_PREFIX.sub("", raw)]):
        norm = normalize_model(text)
        if not norm:
            continue
        exact = catalog.by_norm.get(norm)
        family = [p for p in _family_match(catalog, norm) if p is not exact]
        if exact and family:
            # Same identifier names a product and a different family: let the user choose.
            return Resolution("family", [exact, *family])
        if exact:
            return Resolution("exact", [exact])
        if family:
            return Resolution("family", family)
        if len(norm) >= 4 and any(ch.isdigit() for ch in norm):
            prefixed = [p for p in catalog.products if p.model_norm.startswith(norm)]
            families = {p.family_id for p in prefixed}
            if prefixed:
                kind = "family" if len(families) <= _MAX_PREFIX_FAMILIES else "many_families"
                return Resolution(kind, prefixed)

    norm = normalize_model(_BRAND_PREFIX.sub("", raw))
    if norm and any(ch.isdigit() for ch in norm):
        hits = process.extract(norm, list(catalog.by_norm), scorer=fuzz.ratio, limit=5, score_cutoff=82)
        if hits:
            return Resolution("fuzzy", [catalog.by_norm[h[0]] for h in hits])

    if sum(ch.isalpha() for ch in raw) >= 3:
        scores, _ = retriever.search(raw, limit=20)
        ranked = sorted(scores, key=scores.get, reverse=True)[:5]
        if ranked:
            return Resolution("name_search", [catalog.by_sku[s] for s in ranked])
    return Resolution("none")


def _family_match(catalog: Catalog, norm: str) -> list[Product]:
    """Exact family-id match, plus sibling tier families (GBH18V-100 -> also GBH18V-100CP)."""
    for fid, members in catalog.families.items():
        if normalize_model(family_base(fid)) == norm and (len(members) > 1 or catalog.related_families(members[0])):
            products = list(members)
            for related in catalog.related_families(members[0]):
                products.extend(catalog.families[related])
            return products
    return []
