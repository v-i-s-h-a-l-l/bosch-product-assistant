"""State shared by tool calls within one session."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.catalog.models import Product
from app.catalog.repository import Catalog
from app.catalog.search import Retriever


class ToolInputError(ValueError):
    """Bad tool input the LLM can fix; returned to it as a structured error, never raised to the user."""

    def __init__(self, message: str, **details: Any):
        super().__init__(message)
        self.details = details


@dataclass
class ToolResult:
    """What a tool returns: JSON for the LLM plus the products it surfaced (for the evidence ledger)."""

    data: dict[str, Any]
    products: list[Product] = field(default_factory=list)


@dataclass
class ToolContext:
    catalog: Catalog
    retriever: Retriever
    today: date
