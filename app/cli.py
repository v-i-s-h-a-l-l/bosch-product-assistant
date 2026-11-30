"""Terminal chat: `python run.py chat`. Commands: /new, /debug, /quit."""

from __future__ import annotations

import json
import logging
import sys

from app.agent.service import ChatService

_DIM, _BOLD, _RESET = "\033[2m", "\033[1m", "\033[0m"


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    service = ChatService()
    mode = f"model {service.settings.llm.model}" if service.agent else "DEGRADED (no LLM key)"
    print(f"{_BOLD}Bosch product assistant{_RESET} ({mode}). Type /new, /debug or /quit.\n")

    session_id, show_debug = None, False
    while True:
        try:
            text = input(f"{_BOLD}you>{_RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text in ("/quit", "/exit"):
            return
        if text == "/new":
            session_id = None
            print(f"{_DIM}(new chat){_RESET}\n")
            continue
        if text == "/debug":
            show_debug = not show_debug
            print(f"{_DIM}(debug {'on' if show_debug else 'off'}){_RESET}\n")
            continue

        response = service.handle(text, session_id, on_event=_print_event)
        session_id = response.session_id
        print(f"\n{_BOLD}assistant [{response.type}]>{_RESET}\n{response.message}\n")
        for option in response.suggested_replies:
            print(f"  {_DIM}→ {option}{_RESET}")
        if show_debug:
            debug = {k: response.debug.get(k) for k in
                     ("tools", "usage", "cost_usd", "latency_ms", "validator_violations", "fallback")}
            print(f"{_DIM}{json.dumps(debug, indent=1, ensure_ascii=False)[:3000]}{_RESET}")
        print()


def _print_event(event: dict) -> None:
    if event.get("type") == "status":
        print(f"{_DIM}  … {event['text']}{_RESET}")


if __name__ == "__main__":
    main()
