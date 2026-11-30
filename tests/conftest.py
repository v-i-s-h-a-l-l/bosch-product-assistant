import json
import os
from datetime import date

import pytest

# Tests must never use a real key from .env (load_dotenv does not override existing variables).
os.environ["OPENAI_API_KEY"] = ""
os.environ["ACCESS_PASSWORD"] = ""

from app.config import get_settings
from app.catalog.repository import Catalog
from app.catalog.search import Retriever
from app.tools.context import ToolContext
from app.tools.registry import execute_tool

TODAY = date(2026, 11, 30)


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog.load(get_settings().db_path)


@pytest.fixture(scope="session")
def ctx(catalog) -> ToolContext:
    return ToolContext(catalog, Retriever(catalog), TODAY)


@pytest.fixture
def run_tool(ctx):
    """Execute a tool exactly as the agent would and return the parsed JSON output."""
    def _run(name: str, **arguments):
        execution = execute_tool(ctx, name, json.dumps(arguments), max_chars=20_000)
        return json.loads(execution.output)
    return _run
