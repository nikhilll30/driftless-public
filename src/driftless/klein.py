"""FLUX 3 Image Klein API client. See docs/bfl-api-notes.md."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from driftless.budget import check_paid_call
from driftless.cache import cache_key, get_bytes, put_bytes
from driftless.config import get_settings
from driftless.storage import save_bytes

BBox = tuple[int, int, int, int]  # (x0, y0, x1, y1), half-open input pixels
ENDPOINT = "https://api.bfl.ai/v1/flux-3-image-klein"
PRICES_USD = {"768sq": 0.008, "1k": 0.009, "1.5k": 0.011, "2k": 0.014, "4k": 0.036}
RESOLUTIONS = {"768SQ": "768sq", "1K": "1k", "1.5K": "1.5k", "2K": "2k", "4K": "4k"}


@dataclass
class EditResult:
    output_path: str
    request_id: str
    cost_usd: float
    latency_s: float


def validate_bbox(bbox: BBox, size: tuple[int, int]) -> None:
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise ValueError("bbox must be a nonempty region inside the input image")


def _retryable(exc: BaseException, method: str) -> bool:
    if isinstance(exc, httpx.ConnectError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and (
        exc.response.status_code == 429
        or (method != "POST" and 500 <= exc.response.status_code < 600)
    )


def _request(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    deadline: float | None = None,
    **kwargs: Any,
) -> httpx.Response:
    def pause(delay: float) -> None:
        if deadline is not None and time.monotonic() + delay >= deadline:
            raise TimeoutError("BFL polling exceeded 180 seconds")
        time.sleep(delay)

    for attempt in Retrying(
        retry=retry_if_exception(lambda exc: _retryable(exc, method)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        sleep=pause,
        reraise=True,
    ):
        with attempt:
            remaining = 60.0 if deadline is None else min(60.0, deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError("BFL polling exceeded 180 seconds")
            if method == "POST":
                check_paid_call()
            response = client.request(method, url, timeout=remaining, **kwargs)
            response.raise_for_status()
            return response
    raise AssertionError("unreachable")


def _bfl_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.scheme != "https" or not (host == "bfl.ai" or host.endswith(".bfl.ai")):
        raise ValueError("BFL polling URL must be HTTPS on bfl.ai")
    return url


def _run(payload: dict[str, Any], source: Image.Image | None, bbox: BBox | None) -> EditResult:
    # Seeded requests are deterministic, so an identical request is served from the cache
    # for free. Unseeded requests are always sent (the caller wants a fresh sample).
    cached_key = cache_key("bfl", ENDPOINT, payload) if payload.get("seed") is not None else None
    if cached_key is not None:
        hit = get_bytes("bfl", cached_key)
        if hit is not None:
            return EditResult(str(save_bytes(hit)), f"cache:{cached_key[:16]}", 0.0, 0.0)
    check_paid_call()
    key = get_settings().bfl_api_key.get_secret_value()
    if not key:
        raise ValueError("BFL_API_KEY is required")
    started = time.monotonic()
    request_id: str | None = None
    cost: float | None = None
    cost_source = "unknown"
    status = "submission_failed"
    try:
        with httpx.Client(timeout=60) as client:
            headers = {"x-key": key}
            request_payload = {
                k: v for k, v in payload.items() if k != "resolution" or "width" not in payload
            }
            try:
                submitted = _request(
                    client, "POST", ENDPOINT, headers=headers, json=request_payload
                ).json()
            except (httpx.ConnectError, httpx.HTTPStatusError) as exc:
                # Connection failures and 4xx rejections never create a billable task.
                if isinstance(exc, httpx.ConnectError) or exc.response.status_code < 500:
                    cost, cost_source = 0.0, "not_submitted"
                raise
            request_id = str(submitted["id"])
            # The API returns credits, not dollars. Fall back to the published tier estimate.
            if submitted.get("cost") is not None:
                cost = float(submitted["cost"]) * 0.01
                cost_source = "api"
            else:
                cost = PRICES_USD[payload["resolution"]]
                cost_source = "published_estimate"
            status = "accepted"
            polling_url = _bfl_url(submitted["polling_url"])
            deadline = time.monotonic() + 180
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("BFL polling exceeded 180 seconds")
                time.sleep(min(2, remaining))
                result = _request(
                    client, "GET", polling_url, headers=headers, deadline=deadline
                ).json()
                status = result["status"]
                if status == "Ready":
                    break
                if status in {
                    "Error",
                    "Failed",
                    "Content Moderated",
                    "Request Moderated",
                    "Task not found",
                }:
                    raise RuntimeError(f"BFL task {request_id}: {status}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("BFL polling exceeded 180 seconds")
            # Signed asset URLs get no API key; they may be on a different CDN.
            sample = result["result"]["sample"]
            if urlparse(sample).scheme != "https":
                raise ValueError("Result download must use HTTPS")
            content = _request(client, "GET", sample).content
            path = save_bytes(content)
            if cached_key is not None:
                put_bytes("bfl", cached_key, content)
            status = "saved"
            return EditResult(
                str(path),
                request_id,
                cost,
                time.monotonic() - started,
            )
    finally:
        log_path = get_settings().cost_log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "endpoint": ENDPOINT,
            "model": "flux-3-image-klein",
            "resolution": payload["resolution"],
            "cost_usd": cost,
            "cost_source": cost_source,
            "latency_s": time.monotonic() - started,
            "request_id": request_id,
            "status": status,
        }
        with log_path.open("a") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")


def _payload(prompt: str, resolution: str, seed: int | None) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    if resolution.upper() not in RESOLUTIONS:
        raise ValueError(f"Unsupported resolution: {resolution}")
    if seed is not None and not 0 <= seed <= 4294967295:
        raise ValueError("seed must be an unsigned 32-bit integer")
    payload: dict[str, Any] = {
        "prompt": prompt,
        "resolution": RESOLUTIONS[resolution.upper()],
        "output_format": "png",
    }
    if seed is not None:
        payload["seed"] = seed
    return payload


def klein_edit(
    image_path: str,
    prompt: str,
    bbox: BBox | None = None,
    resolution: str = "1K",
    seed: int | None = None,
) -> EditResult:
    """Pass bbox as native box guidance; no local restriction is applied."""
    payload = _payload(prompt, resolution, seed)
    with Image.open(image_path) as image:
        source = image.convert("RGB")
    encoded = BytesIO()
    source.save(encoded, format="PNG")
    payload["images"] = [base64.b64encode(encoded.getvalue()).decode("ascii")]
    width, height = source.size
    if not (64 <= width <= 6256 and 64 <= height <= 6256 and width * height <= 16822272):
        raise ValueError("Source dimensions exceed BFL edit limits")
    payload["width"], payload["height"] = width, height
    if bbox is not None:
        validate_bbox(bbox, source.size)
        x0, y0, x1, y1 = bbox
        width, height = source.size
        box = [
            round(y0 / height * 1000),
            round(x0 / width * 1000),
            round(y1 / height * 1000),
            round(x1 / width * 1000),
        ]
        rows = [
            {"id": "edit_region", "from": None, "src_bbox": None, "tgt_bbox": box, "desc": prompt}
        ]
        payload["prompt"] = (
            f"In <ref_image_0>, {prompt}. Apply this change within <edit_region> only. "
            "Keep everything outside this region unchanged. " + json.dumps(rows)
        )
    return _run(payload, source, bbox)


def klein_generate(prompt: str, resolution: str = "1K", seed: int | None = None) -> EditResult:
    """Generate text-to-image; missing server cost uses the published tier estimate."""
    payload = _payload(prompt, resolution, seed)
    if payload["resolution"] == "1k":
        payload.update(width=1024, height=1024)
    return _run(payload, None, None)
