"""`python -m app.ingest` — build data/catalog.db and docs/data_quality.md from the CSV."""

from __future__ import annotations

import logging
import time
from collections import Counter

from app.config import ROOT_DIR, get_settings
from app.ingest.pipeline import build_products, file_sha256, read_rows, write_database
from app.ingest.quality import build_report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    started = time.perf_counter()

    rows = read_rows(settings.csv_path)
    products = build_products(rows)
    write_database(products, settings.db_path, file_sha256(settings.csv_path))

    report = build_report(products, Counter(r["product_type"] for r in rows), settings.today)
    report_path = ROOT_DIR / "docs" / "data_quality.md"
    report_path.write_text(report, encoding="utf-8")

    elapsed = time.perf_counter() - started
    logging.info("Ingested %d products into %s in %.1fs", len(products), settings.db_path, elapsed)
    logging.info("Data-quality report written to %s", report_path)


if __name__ == "__main__":
    main()
