"""Tool registry: OpenAI function schemas, argument validation, safe execution, size capping."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from app.tools.alternatives import get_alternatives
from app.tools.compatibility import check_compatibility
from app.tools.context import ToolContext, ToolInputError, ToolResult
from app.tools.find import find_products
from app.tools.lookup import lookup_product
from app.tools.schemas import (
    CheckCompatibilityArgs,
    CompareProductsArgs,
    FindProductsArgs,
    GetAlternativesArgs,
    GetVariantsArgs,
    LookupProductArgs,
)
from app.tools.variants import compare_products, get_variants

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, Any], ToolResult]

    def openai_schema(self) -> dict[str, Any]:
        schema = compact_schema(self.args_model.model_json_schema())
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": schema}}


def compact_schema(node: Any) -> Any:
    """Shrink Pydantic's JSON schema (sent on every LLM call): drop titles and null defaults,
    collapse `anyOf: [X, null]` to X. Optional fields stay optional via `required`."""
    if isinstance(node, list):
        return [compact_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    any_of = node.get("anyOf")
    if any_of and len(any_of) == 2 and {"type": "null"} in any_of:
        merged = {k: v for k, v in node.items() if k != "anyOf"}
        merged.update(next(s for s in any_of if s != {"type": "null"}))
        node = merged
    out = {}
    for key, value in node.items():
        if key == "title" or (key == "default" and value in (None, [], {})):
            continue
        out[key] = compact_schema(value) if key != "properties" else {
            name: compact_schema(prop) for name, prop in value.items()}
    return out


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("lookup_product",
             "Identify a product by model number, SKU, UPC or name (format-tolerant). Returns details, "
             "status note, replacement if discontinued, sibling variants; or a family's variants.",
             LookupProductArgs, lookup_product),
    ToolSpec("find_products",
             "Search by need (query) and/or filters incl. numeric specs with units. Results grouped by "
             "kit family, with facets when there are many. Discontinued excluded unless requested.",
             FindProductsArgs, find_products),
    ToolSpec("get_variants",
             "All variants of a family (tool-only, kits, L-BOXX, PROFACTOR) with contents, MSRP, "
             "difference vs tool-only, status.",
             GetVariantsArgs, get_variants),
    ToolSpec("compare_products",
             "Compare 2-4 exact models side by side with computed differences.",
             CompareProductsArgs, compare_products),
    ToolSpec("check_compatibility",
             "Does a battery/accessory/tool work with another product or something the user owns? "
             "Uses only catalog platform and compatibility data.",
             CheckCompatibilityArgs, check_compatibility),
    ToolSpec("get_alternatives",
             "For a non-Active product: official replacement (with differences), Active same-family "
             "variants, similar Active products.",
             GetAlternativesArgs, get_alternatives),
)
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


def openai_tool_schemas() -> list[dict[str, Any]]:
    return [tool.openai_schema() for tool in TOOLS]


@dataclass
class ToolExecution:
    name: str
    arguments: dict[str, Any]
    output: str              # JSON string sent back to the LLM
    result: ToolResult | None
    error: str | None = None


def execute_tool(ctx: ToolContext, name: str, raw_arguments: str, max_chars: int) -> ToolExecution:
    """Run one tool call. Never raises: errors are returned to the LLM as structured JSON."""
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return _error(name, {}, "Arguments were not valid JSON.")

    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return _error(name, arguments, f"Unknown tool '{name}'. Available: {', '.join(TOOLS_BY_NAME)}.")
    try:
        parsed = tool.args_model.model_validate(arguments)
    except ValidationError as exc:
        issues = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]]
        return _error(name, arguments, "Invalid arguments.", issues=issues)
    try:
        result = tool.handler(ctx, parsed)
    except ToolInputError as exc:
        return _error(name, arguments, str(exc), **exc.details)
    except Exception:  # a tool bug must not take down the conversation
        log.exception("Tool %s failed", name)
        return _error(name, arguments, "Internal tool error. Try a different approach or tell the user.")

    output = cap_json(result.data, max_chars)
    return ToolExecution(name, arguments, output, result)


def _error(name: str, arguments: dict, message: str, **details: Any) -> ToolExecution:
    payload = {"error": message, **details}
    return ToolExecution(name, arguments, json.dumps(payload, ensure_ascii=False), None, error=message)


def cap_json(data: dict[str, Any], max_chars: int) -> str:
    """Serialise, halving the longest list until the payload fits (keeps token use bounded)."""
    data = dict(data)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    while len(text) > max_chars:
        lists = [(k, v) for k, v in data.items() if isinstance(v, list) and len(v) > 1]
        if not lists:
            break
        key, longest = max(lists, key=lambda kv: len(json.dumps(kv[1], ensure_ascii=False)))
        data[key] = longest[: len(longest) // 2]
        data["truncated"] = f"'{key}' shortened to fit; ask for more if needed."
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text) > max_chars:  # still too big: stay valid JSON
        raw, keep = text, max_chars - 120
        while True:  # re-escaping quotes can inflate the slice, so shrink until it fits
            text = json.dumps({"truncated": "Result too large; narrow the request.",
                               "partial": raw[:keep]}, ensure_ascii=False)
            if len(text) <= max_chars or keep <= 0:
                break
            keep = int(keep * 0.9)
    return text
