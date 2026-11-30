"""CSV -> Product records -> SQLite (products, FTS5 index, specs).

Run with `python -m app.ingest`. The database is written to a temp file and swapped in
atomically, so a running server never sees a half-built catalog.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app.catalog.families import family_id, family_name, variant_label
from app.catalog.models import ACTIVE, COMING_SOON, DISCONTINUED, OUT_OF_STOCK, Product
from app.catalog.normalize import (
    normalize_model,
    normalize_power_type,
    normalize_product_type,
    parse_measure,
    split_pipe,
    to_float,
    to_int,
    yes_no,
)

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = (
    "sku", "model_number", "upc", "brand", "product_name", "category", "subcategory",
    "product_type", "product_line", "status", "launch_date", "discontinued_date",
    "replacement_model", "msrp_usd", "short_description", "long_description", "key_features",
    "whats_in_the_box", "power_source", "voltage_v", "battery_platform", "battery_included",
    "motor_type", "weight_lbs", "dimensions_in", "compatible_with", "technical_specs",
    "connectivity", "warranty", "certifications", "country_of_origin", "avg_rating",
    "review_count", "available_at", "product_url", "image_url", "last_updated",
)

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE products (
    sku          TEXT PRIMARY KEY,
    model_number TEXT NOT NULL UNIQUE,
    model_norm   TEXT NOT NULL,
    upc          TEXT NOT NULL,
    family_id    TEXT NOT NULL,
    data         TEXT NOT NULL
);
CREATE INDEX idx_products_model_norm ON products(model_norm);
CREATE INDEX idx_products_upc ON products(upc);
CREATE INDEX idx_products_family ON products(family_id);
CREATE TABLE product_specs (
    sku       TEXT NOT NULL,
    key       TEXT NOT NULL,
    value     TEXT NOT NULL,
    num_min   REAL,
    num_max   REAL
);
CREATE INDEX idx_specs_key ON product_specs(key, num_max);
CREATE VIRTUAL TABLE products_fts USING fts5(
    sku UNINDEXED, model_number, product_name, taxonomy, description, features, compatible_with,
    tokenize = 'porter unicode61'
);
"""


class CatalogSchemaError(ValueError):
    """The CSV does not have the columns the pipeline expects."""


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read every column as a string (keeps UPC leading zeros, D1) with explicit UTF-8 (N7)."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise CatalogSchemaError(f"CSV is missing columns: {sorted(missing)}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


class CatalogDataError(ValueError):
    """The CSV has the right columns but its content looks wrong."""


KNOWN_STATUSES = frozenset({ACTIVE, DISCONTINUED, COMING_SOON, OUT_OF_STOCK})
MIN_SIZE_RATIO = 0.8     # refuse a file with under 80% of the rows currently loaded
_MAX_REPORTED = 5


def current_row_count(db_path: Path) -> int | None:
    """Rows in the catalog being replaced, or None if there is no readable one."""
    if not db_path.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            return con.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error:
        return None


def _valid_price(raw: str) -> bool:
    try:
        price = float(raw)
    except ValueError:
        return False
    return math.isfinite(price) and price > 0


def check_rows(rows: list[dict[str, str]], previous_count: int | None, allow_shrink: bool = False) -> None:
    """Stop a broken export (empty, cut off, bad values) from replacing a good catalog."""
    if not rows:
        raise CatalogDataError("The CSV has no rows.")
    problems = []
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        if not row["sku"] or not row["model_number"]:
            problems.append(f"line {line}: missing sku or model_number")
        if not _valid_price(row["msrp_usd"]):
            problems.append(f"line {line}: msrp_usd '{row['msrp_usd']}' is not a positive number")
        if row["status"] not in KNOWN_STATUSES:
            problems.append(f"line {line}: unknown status '{row['status']}'")
    if problems:
        more = f" (and {len(problems) - _MAX_REPORTED} more)" if len(problems) > _MAX_REPORTED else ""
        raise CatalogDataError("Bad rows: " + "; ".join(problems[:_MAX_REPORTED]) + more)
    if previous_count and not allow_shrink and len(rows) < previous_count * MIN_SIZE_RATIO:
        raise CatalogDataError(
            f"The CSV has {len(rows)} rows but the current catalog has {previous_count}. If the "
            "removal is intended, run `python -m app.ingest --allow-shrink`.")


def _parse_specs(raw: str, model: str) -> dict:
    if not raw:
        return {}
    try:
        specs = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("Invalid technical_specs JSON for %s; treating as empty", model)
        return {}
    return specs if isinstance(specs, dict) else {}


def build_products(rows: list[dict[str, str]]) -> list[Product]:
    specs_by_model = {row["model_number"]: _parse_specs(row["technical_specs"], row["model_number"])
                      for row in rows}

    families: dict[str, list[dict[str, str]]] = defaultdict(list)
    fam_of: dict[str, str] = {}
    for row in rows:
        specs = specs_by_model[row["model_number"]]
        fid = family_id(row["model_number"], row["category"], specs.get("kit_type"))
        fam_of[row["model_number"]] = fid
        families[fid].append(row)
    names = {fid: family_name(fid, [(r["model_number"], r["product_name"]) for r in members])
             for fid, members in families.items()}

    products = []
    for row in rows:
        model = row["model_number"]
        specs = specs_by_model[model]
        ranges = {key: rng for key, value in specs.items() if (rng := parse_measure(value))}
        products.append(Product(
            sku=row["sku"],
            model_number=model,
            model_norm=normalize_model(model),
            upc=row["upc"],
            brand=row["brand"],
            product_name=row["product_name"],
            category=row["category"],
            subcategory=row["subcategory"],
            product_type=normalize_product_type(row["product_type"]),
            product_line=row["product_line"] or None,
            status=row["status"],
            launch_date=row["launch_date"] or None,
            discontinued_date=row["discontinued_date"] or None,
            replacement_model=row["replacement_model"] or None,
            last_updated=row["last_updated"],
            msrp_usd=float(row["msrp_usd"]),
            available_at=split_pipe(row["available_at"]),
            product_url=row["product_url"],
            image_url=row["image_url"] or None,
            avg_rating=to_float(row["avg_rating"]),
            review_count=to_int(row["review_count"]),
            warranty=row["warranty"] or None,
            short_description=row["short_description"],
            long_description=row["long_description"] or None,
            key_features=split_pipe(row["key_features"]),
            whats_in_the_box=split_pipe(row["whats_in_the_box"]),
            power_source=row["power_source"],
            power_type=normalize_power_type(row["power_source"]),
            voltage_v=to_float(row["voltage_v"]),
            battery_platform=row["battery_platform"] or None,
            battery_included=yes_no(row["battery_included"]),
            motor_type=row["motor_type"] or None,
            weight_lbs=to_float(row["weight_lbs"]),
            dimensions_in=row["dimensions_in"] or None,
            compatible_with=split_pipe(row["compatible_with"]),
            specs=specs,
            spec_ranges=ranges,
            connectivity=row["connectivity"] or "Not connected",
            bluetooth="bluetooth" in row["connectivity"].lower(),
            certifications=row["certifications"] or None,
            country_of_origin=row["country_of_origin"] or None,
            family_id=fam_of[model],
            family_name=names[fam_of[model]],
            variant_label=variant_label(row["product_name"], row["category"], specs),
        ))
    return products


def _fts_row(p: Product) -> tuple:
    taxonomy = " ".join(filter(None, [p.brand, p.category, p.subcategory, p.product_type,
                                      p.product_line, p.tier]))
    description = " ".join(filter(None, [p.short_description, p.long_description]))
    features = " ".join(p.key_features + p.whats_in_the_box)
    return (p.sku, p.model_number, p.product_name, taxonomy, description, features,
            " ".join(p.compatible_with))


def write_database(products: list[Product], db_path: Path, source_hash: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".db.tmp")
    tmp_path.unlink(missing_ok=True)
    con = sqlite3.connect(tmp_path)
    try:
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)",
            [(p.sku, p.model_number, p.model_norm, p.upc, p.family_id,
              json.dumps(p.to_json(), ensure_ascii=False)) for p in products],
        )
        con.executemany(
            "INSERT INTO product_specs VALUES (?, ?, ?, ?, ?)",
            [(p.sku, key, json.dumps(value, ensure_ascii=False),
              *(p.spec_ranges.get(key) or (None, None)))
             for p in products for key, value in p.specs.items()],
        )
        con.executemany("INSERT INTO products_fts VALUES (?, ?, ?, ?, ?, ?, ?)",
                        [_fts_row(p) for p in products])
        con.executemany("INSERT INTO meta VALUES (?, ?)", [
            ("built_at", datetime.now(timezone.utc).isoformat(timespec="seconds")),
            ("source_sha256", source_hash),
            ("row_count", str(len(products))),
        ])
        con.commit()
    finally:
        con.close()
    os.replace(tmp_path, db_path)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
