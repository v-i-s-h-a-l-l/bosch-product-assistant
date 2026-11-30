"""Cross-platform task runner.

    python run.py setup      install pinned dependencies and build the catalog
    python run.py ingest     rebuild data/catalog.db and docs/data_quality.md
    python run.py serve      web chat UI at http://127.0.0.1:8000
    python run.py chat       terminal chat
    python run.py test       unit tests (no API key needed)
    python run.py eval [--model MODEL] [--cases FILE] [--only ID ...]
"""

from __future__ import annotations

import subprocess
import sys


def _run(*args: str) -> int:
    return subprocess.call([sys.executable, *args])


def main() -> int:
    command, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("help", [])
    if command == "setup":
        return _run("-m", "pip", "install", "-r", "requirements.txt") or _run("-m", "app.ingest")
    if command == "ingest":
        return _run("-m", "app.ingest")
    if command == "serve":
        return _run("-m", "uvicorn", "app.api.server:app", "--host", "127.0.0.1", "--port", "8000", *rest)
    if command == "chat":
        return _run("-m", "app.cli")
    if command == "test":
        return _run("-m", "pytest", "-q", *rest)
    if command == "eval":
        return _run("-m", "eval.run", *rest)
    print(__doc__)
    return 0 if command == "help" else 1


if __name__ == "__main__":
    sys.exit(main())
