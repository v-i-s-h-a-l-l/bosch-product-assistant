"""Pydantic argument models. They validate LLM tool calls and generate the JSON schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal[
    "Power Tools", "Accessories", "Measuring Tools", "Rotary Tool Accessories", "Jobsite Apparel",
    "Hand Tools", "Rotary Tools", "Digital Fabrication", "Batteries & Chargers", "Storage & Organization",
]
Status = Literal["Active", "Discontinued", "Temporarily Out of Stock", "Coming Soon"]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LookupProductArgs(_Args):
    identifier: str = Field(
        description="Model number, SKU, UPC or product name exactly as the user wrote it, "
                    "e.g. 'gsr18v535cn', 'GBH18V-100', '000346265422', 'Dremel 8240'.")


class SpecFilter(_Args):
    key: str = Field(description="Spec key, e.g. max_torque_in_lbs, no_load_speed_rpm, capacity_ah, "
                                 "watt_hours, working_range_ft, beam_color, diameter_in, tpi.")
    op: Literal["gt", "gte", "lt", "lte", "eq", "contains"]
    value: float | str | bool
    unit: Literal["in", "mm", "ft", "m"] | None = Field(
        default=None, description="Unit the user gave; mm/m are converted.")


class ProductFilters(_Args):
    category: Category | None = None
    product_type: str | None = Field(
        default=None, description="e.g. 'Impact Driver', 'Rotary Hammer', 'Jigsaw Blade', 'Battery Pack'.")
    brand: Literal["Bosch", "Dremel", "RotoZip", "CST/berger"] | None = None
    battery_platform: Literal["18V", "12V"] | None = None
    power_type: Literal["cordless", "corded", "manual", "non-powered", "disposable-batteries"] | None = None
    motor_type: Literal["Brushless", "Brushed"] | None = None
    tier: Literal["Standard", "Compact", "PROFACTOR"] | None = None
    kit: Literal["tool_only", "with_batteries"] | None = Field(
        default=None, description="Bare tool vs kit with batteries.")
    bluetooth: bool | None = None
    statuses: list[Status] | None = Field(
        default=None, description="Default: all except Discontinued.")
    min_price: float | None = None
    max_price: float | None = None
    min_rating: float | None = None
    compatible_with: str | None = Field(
        default=None, description="Text in the compatibility list, e.g. 'Dremel 4000', 'SDS-plus'.")
    spec_filters: list[SpecFilter] = Field(default_factory=list)


class FindProductsArgs(_Args):
    query: str | None = Field(
        default=None, description="Short English keywords, e.g. 'cut ceramic tile'. Omit for pure filtering.")
    filters: ProductFilters = Field(default_factory=ProductFilters)
    sort: Literal["relevance", "price_asc", "price_desc", "rating", "weight_asc", "spec_desc", "spec_asc"] = "relevance"
    sort_spec_key: str | None = Field(default=None, description="Spec key used by spec_desc / spec_asc.")
    limit: int = Field(default=6, ge=1, le=10)


class GetVariantsArgs(_Args):
    model: str = Field(description="Any model number in the family, or the base model, e.g. 'GSB18V-190'.")


class CompareProductsArgs(_Args):
    models: list[str] = Field(min_length=2, max_length=4, description="2-4 exact model numbers.")


class CheckCompatibilityArgs(_Args):
    item: str = Field(description="Model number, or text such as 'Bosch 12V battery'.")
    target: str = Field(description="Model number, or text such as 'DeWalt jigsaw'.")


class GetAlternativesArgs(_Args):
    model: str = Field(description="Model number of a discontinued, out-of-stock or coming-soon product.")
    limit: int = Field(default=3, ge=1, le=5)
