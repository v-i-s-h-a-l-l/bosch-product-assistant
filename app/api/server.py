"""FastAPI app: JSON + Server-Sent-Events chat endpoints and the static chat widget.

Run: `python run.py serve` (or `uvicorn app.api.server:app`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent.service import ChatResponse, ChatService
from app.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' https: data:; style-src 'self'; "
                               "script-src 'self'; connect-src 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

settings = get_settings()
app = FastAPI(title="Bosch Product Assistant", docs_url="/api/docs" if settings.expose_debug else None,
              redoc_url=None, openapi_url="/openapi.json" if settings.expose_debug else None)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
service: ChatService | None = None


def get_service() -> ChatService:
    global service
    if service is None:
        service = ChatService()
    return service


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)


class ResetRequest(BaseModel):
    session_id: str = Field(max_length=64)


def _authorised(header: str, password: str) -> bool:
    """HTTP Basic auth; any user name, the shared password."""
    scheme, _, encoded = header.partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        supplied = base64.b64decode(encoded).decode("utf-8").partition(":")[2]
    except (ValueError, UnicodeDecodeError):
        return False
    return secrets.compare_digest(supplied.encode(), password.encode())


@app.middleware("http")
async def security_headers(request: Request, call_next):
    password = settings.access_password
    if password and request.url.path != "/api/health" \
            and not _authorised(request.headers.get("authorization", ""), password):
        return Response("Password required.", 401, {"WWW-Authenticate": 'Basic realm="assistant"'})
    response = await call_next(request)
    response.headers.update(_SECURITY_HEADERS)
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    svc = get_service()
    status = {
        "status": "ok",
        "mode": "agent" if svc.agent else "degraded",
        "model": svc.settings.llm.model if svc.agent else None,
        "products": len(svc.catalog.products),
        "moderation": svc.moderator is not None,
    }
    if settings.expose_debug:
        status.update(spent_today_usd=round(svc.budget.spent_today, 4),
                      spent_total_usd=round(svc.budget.spent_total, 4),
                      total_budget_usd=svc.budget.total_budget_usd)
    return status


def public_view(response: ChatResponse) -> dict:
    """What the browser gets; internal debug data only when explicitly enabled."""
    data = asdict(response)
    if not settings.expose_debug:
        data.pop("debug", None)
    return data


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request) -> dict:
    svc = get_service()
    ip = request.client.host if request.client else "unknown"
    response = await asyncio.to_thread(svc.handle, body.message, body.session_id, ip)
    return public_view(response)


@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    """Streams progress events while the answer is produced and verified, then the reply.

    The final message is sent only after the grounding validator has passed it.
    """
    svc = get_service()
    ip = request.client.host if request.client else "unknown"
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def on_event(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ("progress", event))

    async def produce() -> None:
        try:
            response = await asyncio.to_thread(svc.handle, body.message, body.session_id, ip, on_event)
            await queue.put(("reply", public_view(response)))
        except Exception:  # never leave the client hanging
            logging.exception("Chat request failed")
            await queue.put(("error", {"message": "Something went wrong. Please try again."}))
        finally:
            await queue.put(None)

    async def events():
        task = asyncio.create_task(produce())
        while (item := await queue.get()) is not None:
            kind, payload = item
            yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        await task

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/reset")
def reset(body: ResetRequest) -> dict:
    get_service().reset(body.session_id)
    return {"ok": True}
