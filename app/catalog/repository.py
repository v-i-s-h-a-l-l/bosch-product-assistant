"""Read-only access to the built catalog.

Products are loaded into memory once (2,261 rows, a few MB) and indexed by model, SKU, UPC and
family. SQLite remains the system of record and the full-text (FTS5/BM25) engine. At a larger
scale the in-memory indexes would be replaced by SQL queries behind this same interface.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path

from app.catalog.models import ACTIVE, Product
from app.catalog.normalize import normalize_model

_STATUS_ORDER = {ACTIVE: 0, "Temporarily Out of Stock": 1, "Coming Soon": 2, "Discontinued": 3}
_FTS_TOKEN = re.compile(r"[a-z0-9]+")
# Column weights for bm25(): sku (unindexed), model_number, product_name, taxonomy,
# description, features, compatible_with.
_BM25_WEIGHTS = (0.0, 8.0, 6.0, 4.0, 1.0, 1.5, 1.0)


class CatalogNotBuiltError(FileNotFoundError):
    """data/catalog.db is missing: run `python -m app.ingest` first."""


class Catalog:
    def __init__(self, products: list[Product], connection: sqlite3.Connection):
        self._con = connection
        self._lock = threading.Lock()
        self.products = products
        self.by_sku = {p.sku: p for p in products}
        self.by_model = {p.model_number: p for p in products}
        self.by_norm = {p.model_norm: p for p in products}
        self.by_upc: dict[str, list[Product]] = defaultdict(list)
        self.families: dict[str, list[Product]] = defaultdict(list)
        for p in products:
            self.by_upc[p.upc].append(p)
            self.families[p.family_id].append(p)
        for members in self.families.values():
            members.sort(key=lambda p: (p.msrp_usd, p.model_number))
        self.product_types = sorted({p.product_type for p in products})
        self.vocabulary = self._build_vocabulary(products)

    @classmethod
    def load(cls, db_path: Path) -> Catalog:
        if not db_path.exists():
            raise CatalogNotBuiltError(f"{db_path} not found. Run `python -m app.ingest` first.")
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
        rows = con.execute("SELECT data FROM products ORDER BY rowid").fetchall()
        return cls([Product.from_json(json.loads(data)) for (data,) in rows], con)

    @staticmethod
    def _build_vocabulary(products: list[Product]) -> set[str]:
        words: set[str] = set()
        for p in products:
            text = " ".join([p.brand, p.product_name, p.product_type, p.category, p.subcategory])
            words.update(w for w in _FTS_TOKEN.findall(text.lower()) if len(w) > 2)
        return words

    # ---- lookups -------------------------------------------------------------------------

    def get(self, model_number: str) -> Product | None:
        return self.by_model.get(model_number) or self.by_norm.get(normalize_model(model_number))

    def family_of(self, product: Product) -> list[Product]:
        return self.families[product.family_id]

    def related_families(self, product: Product) -> list[str]:
        """Sibling families sharing the base model, e.g. GBH18V-100 (Compact) and GBH18V-100CP."""
        base = re.sub(r"CP$", "", product.family_id)
        return sorted(fid for fid in self.families
                      if fid != product.family_id and re.sub(r"CP$", "", fid) == base)

    @staticmethod
    def status_rank(product: Product) -> int:
        return _STATUS_ORDER.get(product.status, 9)

    # ---- full-text search ------------------------------------------------------------------

    def keyword_search(self, terms: list[str], limit: int = 200) -> list[tuple[str, float]]:
        """BM25 over FTS5. Terms are OR-ed; rows matching more terms rank higher.

        Returns (sku, score) with higher = better.
        """
        terms = [t for t in terms if t]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        sql = (f"SELECT sku, bm25(products_fts, {', '.join(map(str, _BM25_WEIGHTS))}) AS rank "
               "FROM products_fts WHERE products_fts MATCH ? ORDER BY rank LIMIT ?")
        with self._lock:
            rows = self._con.execute(sql, (match, limit)).fetchall()
        return [(sku, -rank) for sku, rank in rows]
