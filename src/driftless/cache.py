"""Content-addressed cache for paid results, stored under DATA_DIR/cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from driftless.config import get_settings
from driftless.storage import data_path


def cache_key(*parts: Any) -> str:
    """Stable SHA-256 over JSON-serialisable parts (dict keys sorted)."""
    digest = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else json.dumps(part, sort_keys=True).encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _path(namespace: str, key: str, suffix: str) -> Path:
    return data_path(f"cache/{namespace}/{key[:2]}/{key}{suffix}")


def get_json(namespace: str, key: str) -> Any | None:
    if not get_settings().cache_enabled:
        return None
    path = _path(namespace, key, ".json")
    try:
        return json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):
        return None


def put_json(namespace: str, key: str, value: Any) -> None:
    if not get_settings().cache_enabled:
        return
    path = _path(namespace, key, ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True))
    tmp.replace(path)


def get_bytes(namespace: str, key: str) -> bytes | None:
    if not get_settings().cache_enabled:
        return None
    path = _path(namespace, key, ".bin")
    return path.read_bytes() if path.is_file() else None


def put_bytes(namespace: str, key: str, value: bytes) -> None:
    if not get_settings().cache_enabled:
        return
    path = _path(namespace, key, ".bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(value)
    tmp.replace(path)
