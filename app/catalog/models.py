"""Typed product record shared by the ingest pipeline, the repository and the tools."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

ACTIVE = "Active"
DISCONTINUED = "Discontinued"
COMING_SOON = "Coming Soon"
OUT_OF_STOCK = "Temporarily Out of Stock"
STATUSES = (ACTIVE, DISCONTINUED, COMING_SOON, OUT_OF_STOCK)


@dataclass(frozen=True, eq=False)
class Product:
    # identity
    sku: str
    model_number: str
    model_norm: str
    upc: str
    brand: str
    product_name: str
    # taxonomy
    category: str
    subcategory: str
    product_type: str
    product_line: str | None
    # lifecycle
    status: str
    launch_date: str | None
    discontinued_date: str | None
    replacement_model: str | None
    last_updated: str
    # commercial
    msrp_usd: float
    available_at: tuple[str, ...]
    product_url: str
    image_url: str | None
    avg_rating: float | None
    review_count: int | None
    warranty: str | None
    # content
    short_description: str
    long_description: str | None
    key_features: tuple[str, ...]
    whats_in_the_box: tuple[str, ...]
    # power & platform
    power_source: str
    power_type: str
    voltage_v: float | None
    battery_platform: str | None
    battery_included: bool | None
    motor_type: str | None
    # physical
    weight_lbs: float | None
    dimensions_in: str | None
    # compatibility & specs
    compatible_with: tuple[str, ...]
    specs: dict[str, Any]
    spec_ranges: dict[str, tuple[float, float]]
    connectivity: str
    bluetooth: bool
    certifications: str | None
    country_of_origin: str | None
    # derived
    family_id: str
    family_name: str
    variant_label: str

    @property
    def tier(self) -> str | None:
        return self.specs.get("tier")

    @property
    def kit_type(self) -> str | None:
        return self.specs.get("kit_type")

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["spec_ranges"] = {k: list(v) for k, v in self.spec_ranges.items()}
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Product:
        tuple_fields = {"available_at", "key_features", "whats_in_the_box", "compatible_with"}
        kwargs = {}
        for f in fields(cls):
            value = data.get(f.name)
            if f.name in tuple_fields:
                value = tuple(value or ())
            elif f.name == "spec_ranges":
                value = {k: (v[0], v[1]) for k, v in (value or {}).items()}
            kwargs[f.name] = value
        return cls(**kwargs)
