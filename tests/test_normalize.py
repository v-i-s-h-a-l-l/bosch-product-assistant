import pytest

from app.catalog.families import family_id
from app.catalog.normalize import (
    format_inches,
    mm_to_inches,
    normalize_model,
    normalize_power_type,
    normalize_product_type,
    parse_measure,
)


@pytest.mark.parametrize("raw", ["gsr18v535cn", "GSR18V 535CN", "GSR18V-535CN", " gsr18v-535cn "])
def test_model_number_formats_normalise_identically(raw):
    assert normalize_model(raw) == "GSR18V535CN"


@pytest.mark.parametrize("value, expected", [
    (485, (485.0, 485.0)),
    ("0-450/0-1750", (0.0, 1750.0)),
    ("1-3/8", (1.375, 1.375)),
    ("1/2", (0.5, 0.5)),
    ("5/8 (20 mm)", (0.625, 0.625)),
    ("IP54", None),
    ("±1/8 in. at 30 ft.", None),
    (True, None),
])
def test_parse_measure(value, expected):
    assert parse_measure(value) == expected


def test_mm_conversion_reports_nearest_fraction():
    assert format_inches(mm_to_inches(6)) == "15/64"


def test_value_cleanup():
    assert normalize_power_type("Corded (120V AC)") == normalize_power_type("Corded") == "corded"
    assert normalize_product_type("Oscillating Accessorie") == "Oscillating Accessory"
    assert normalize_product_type("mm") == "Hose"


@pytest.mark.parametrize("model, kit_type, expected", [
    ("GBH18V-100N", "Bare tool", "GBH18V-100"),
    ("GBH18V-100B25", "Kit with (2) CORE18V 8.0 Ah batteries", "GBH18V-100"),
    ("GBH18V-100CPNL", "Bare tool with L-BOXX", "GBH18V-100CP"),
    ("GSR12V-800B2", "Kit with (2) 2.0 Ah batteries", "GSR12V-800"),
    ("8240-2/30", None, "8240-KIT"),
])
def test_kit_family_ids(model, kit_type, expected):
    assert family_id(model, "Power Tools", kit_type) == expected
