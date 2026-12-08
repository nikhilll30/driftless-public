"""FastAPI app: JSON API plus the single-page web UI."""

from __future__ import annotations

import hmac
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Annotated, Any

from fastapi import Cookie, FastAPI, Header, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from driftless import service
from driftless.config import get_settings
from driftless.storage import data_path


def _warm_models() -> None:
    try:
        from driftless.drift import _load_models

        _load_models()
    except Exception:  # warm-up is best effort; the first edit loads the models anyway
        logging.getLogger(__name__).exception("model warm-up failed")


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Load torch and the drift models in the background once the server is up, so the
    # page answers at once and the first edit doesn't wait for them.
    if os.environ.get("WARM_MODELS") == "1":
        threading.Thread(target=_warm_models, daemon=True).start()
    yield


app = FastAPI(title="Driftless", description="Image edits that don't drift.", lifespan=_lifespan)


class NewSession(BaseModel):
    image: str = Field(description="Base64 image or data: URL")


class EditRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=service.MAX_INSTRUCTION_CHARS)
    use_guard: bool = True


COOKIE = "driftless_access"


def _cookie_value(code: str) -> str:
    # The cookie holds a keyed digest, never the access code itself.
    return hmac.new(code.encode(), b"driftless-access-cookie", "sha256").hexdigest()


def _authorize(
    code: str | None, cookie: str | None = None, response: Response | None = None
) -> None:
    """Every session, history and image route goes through here.

    The X-Access-Code header works for API clients; a successful check also sets an
    HttpOnly cookie so the browser's <img> requests for that session's photos are covered.
    """
    expected = get_settings().access_code.get_secret_value()
    if not expected:
        return
    by_header = code is not None and hmac.compare_digest(code.encode(), expected.encode())
    by_cookie = cookie is not None and hmac.compare_digest(
        cookie.encode(), _cookie_value(expected).encode()
    )
    if not (by_header or by_cookie):
        raise HTTPException(401, "Access code required")
    if response is not None:
        response.set_cookie(
            COOKIE,
            _cookie_value(expected),
            httponly=True,
            secure=True,
            samesite="strict",
            max_age=7 * 24 * 3600,
        )


def _fail(exc: service.ServiceError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


AccessCode = Annotated[str | None, Header(alias="X-Access-Code")]
AccessCookie = Annotated[str | None, Cookie(alias=COOKIE)]


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return files("driftless").joinpath("static/index.html").read_text()


@app.get("/healthz")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "ok": True,
        "spent_today_usd": round(service.spent_today(), 4),
        "daily_budget_usd": settings.daily_budget_usd,
        "access_code_required": bool(settings.access_code.get_secret_value()),
    }


@app.post("/sessions")
def create_session(
    body: NewSession,
    response: Response,
    x_access_code: AccessCode = None,
    access_cookie: AccessCookie = None,
) -> dict[str, Any]:
    _authorize(x_access_code, access_cookie, response)
    try:
        return service.session_view(service.start_session(body.image))
    except service.ServiceError as exc:
        raise _fail(exc) from exc


@app.post("/sessions/{session_id}/edit")
async def edit_session(
    session_id: str,
    body: EditRequest,
    response: Response,
    x_access_code: AccessCode = None,
    access_cookie: AccessCookie = None,
) -> dict[str, Any]:
    _authorize(x_access_code, access_cookie, response)
    try:
        await run_in_threadpool(service.edit, session_id, body.instruction, body.use_guard)
        return service.session_view(service.get_session(session_id))
    except service.ServiceError as exc:
        raise _fail(exc) from exc


@app.get("/sessions/{session_id}")
def read_session(
    session_id: str,
    response: Response,
    x_access_code: AccessCode = None,
    access_cookie: AccessCookie = None,
) -> dict[str, Any]:
    _authorize(x_access_code, access_cookie, response)
    try:
        return service.session_view(service.get_session(session_id))
    except service.ServiceError as exc:
        raise _fail(exc) from exc


@app.get("/files/{name:path}")
def read_file(
    name: str, x_access_code: AccessCode = None, access_cookie: AccessCookie = None
) -> FileResponse:
    _authorize(x_access_code, access_cookie)
    try:
        path = data_path(name)
    except ValueError as exc:
        raise HTTPException(404) from exc
    # Check the *resolved* location so "images/../sessions/x.json" can't escape the allowlist.
    relative = path.relative_to(get_settings().data_dir.resolve())
    if relative.parts[0] not in {"images", "uploads"} or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})
