"""Session operations shared by the HTTP API, the web UI and the MCP server."""

from __future__ import annotations

import base64
import binascii
import json
import secrets
import threading
from dataclasses import asdict
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from driftless.agent import Session, Turn, load_session, run_turn, save_session
from driftless.budget import BudgetExceeded, paid_call_guard
from driftless.config import get_settings
from driftless.storage import save_bytes

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_INSTRUCTION_CHARS = 500
# One paid edit at a time keeps the daily ceiling honest and the demo cheap.
_edit_lock = threading.Lock()


class ServiceError(ValueError):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def spent_today() -> float:
    """Logged spend since midnight UTC. Unknown-cost records count as one Klein call."""
    path = get_settings().cost_log_path
    if not path.exists():
        return 0.0
    today = datetime.now(UTC).date().isoformat()
    total = 0.0
    with path.open() as log:
        for line in log:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not str(record.get("ts", "")).startswith(today):
                continue
            cost = record.get("cost_usd")
            total += 0.009 if cost is None else float(cost)
    return total


def _check_daily_budget() -> None:
    if spent_today() >= get_settings().daily_budget_usd:
        raise BudgetExceeded("Daily demo budget reached; try again tomorrow")


def decode_image(data: str | bytes) -> bytes:
    """Accept raw bytes, base64 or a data: URL; return a normalised RGB PNG."""
    if isinstance(data, str):
        if data.startswith("data:"):
            data = data.split(",", 1)[-1]
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ServiceError("Image must be base64 encoded") from exc
    else:
        raw = data
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ServiceError("Image is larger than 15 MB", 413)
    try:
        with Image.open(BytesIO(raw)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ServiceError("Not a readable image") from exc
    # Smaller inputs keep every Klein call in its cheapest (~1MP) price tier.
    side = get_settings().max_input_side
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    if min(image.size) < 64:
        raise ServiceError("Image must be at least 64 pixels on each side")
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def start_session(image: str | bytes) -> Session:
    png = decode_image(image)
    # 128 random bits: the id names the session and its uploaded photo, so it must not be guessable.
    session_id = secrets.token_urlsafe(16)
    path = save_bytes(png, f"uploads/{session_id}.png")
    session = Session(session_id, str(path))
    save_session(session)
    return session


def get_session(session_id: str) -> Session:
    try:
        return load_session(session_id)
    except FileNotFoundError as exc:
        raise ServiceError("Unknown session", 404) from exc
    except ValueError as exc:
        raise ServiceError("Invalid session ID", 404) from exc


def edit(session_id: str, instruction: str, use_guard: bool = True) -> Turn:
    instruction = instruction.strip()
    if not instruction or len(instruction) > MAX_INSTRUCTION_CHARS:
        raise ServiceError(f"Instruction must be 1-{MAX_INSTRUCTION_CHARS} characters")
    get_session(session_id)  # fail fast on unknown IDs before waiting for the lock
    if not _edit_lock.acquire(timeout=1):
        raise ServiceError("Another edit is running; try again in a minute", 429)
    try:
        # Load under the lock so a concurrent edit's saved turn is never overwritten.
        session = get_session(session_id)
        _check_daily_budget()
        with paid_call_guard(_check_daily_budget):
            try:
                turn = run_turn(session, instruction, use_guard=use_guard)
            finally:
                save_session(session)
        return turn
    except BudgetExceeded as exc:
        raise ServiceError(str(exc), 429) from exc
    finally:
        _edit_lock.release()


def file_url(path: str) -> str:
    root = get_settings().data_dir.resolve()
    local = Path(path).resolve()
    if not local.is_relative_to(root):
        return ""
    return "/files/" + local.relative_to(root).as_posix()


def session_view(session: Session) -> dict[str, Any]:
    """JSON-safe session with image URLs and a per-turn summary for the UI."""
    data = asdict(session)
    data["current_path"] = session.current_path
    data["original_url"] = file_url(session.original_path)
    data["current_url"] = file_url(session.current_path)
    source = session.original_path
    for raw, turn in zip(data["turns"], session.turns, strict=True):
        final = turn.final
        for attempt in raw["attempts"]:
            attempt["output_url"] = file_url(attempt["output_path"])
        raw["source_url"] = file_url(source)
        raw["final_path"] = final.output_path
        raw["final_url"] = file_url(final.output_path)
        raw["summary"] = {
            "accepted": turn.accepted,
            "score": final.verdict.score,
            "reason": final.verdict.reason,
            "lpips_outside": final.drift.lpips_outside,
            "dino_similarity": final.drift.dino_similarity,
            "pixel_identical_outside": final.drift.pixel_identical_outside,
            "repaired": final.repaired,
            "attempts": len(turn.attempts),
            "cost_usd": sum(a.cost_usd for a in turn.attempts),
        }
        source = final.output_path
    data["total_cost_usd"] = sum(t["summary"]["cost_usd"] for t in data["turns"])
    return data
