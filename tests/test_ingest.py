"""A broken catalog export must never replace a good one."""

import pytest

from app.catalog.search import Retriever
from app.config import get_settings
from app.ingest.pipeline import CatalogDataError, check_rows, current_row_count, read_rows


@pytest.fixture(scope="module")
def rows():
    return read_rows(get_settings().csv_path)


def test_real_catalog_passes(rows, catalog):
    check_rows(rows, current_row_count(get_settings().db_path))


@pytest.mark.parametrize("change, message", [
    ({"msrp_usd": "-5"}, "msrp_usd"),
    ({"msrp_usd": "TBD"}, "msrp_usd"),
    ({"msrp_usd": "nan"}, "msrp_usd"),
    ({"status": "Retired"}, "unknown status"),
    ({"model_number": ""}, "missing sku or model_number"),
])
def test_bad_values_are_rejected(rows, change, message):
    with pytest.raises(CatalogDataError, match=message):
        check_rows([{**rows[0], **change}, *rows[1:]], None)


def test_empty_file_is_rejected():
    with pytest.raises(CatalogDataError, match="no rows"):
        check_rows([], None)


def test_much_smaller_file_needs_explicit_permission(rows):
    with pytest.raises(CatalogDataError, match="--allow-shrink"):
        check_rows(rows[:10], len(rows))
    check_rows(rows[:10], len(rows), allow_shrink=True)


def test_search_skips_products_missing_from_the_catalog(catalog):
    class StaleIndex:
        def search(self, query, limit):
            return [("removed-sku", 1.0)]

    scores, _ = Retriever(catalog, StaleIndex()).search("drill")
    assert scores and "removed-sku" not in scores
