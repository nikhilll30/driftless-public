"""MCP server exposing Driftless to agents (stdio by default)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from driftless import service

server = MCPServer(
    "driftless",
    instructions=(
        "Drift-free image editing. Call start_session with an image, then edit_image once per "
        "change. Each edit is checked for drift outside the edited region and retried or "
        "repaired automatically; results include drift scores and cost."
    ),
)


def _summary(session_id: str) -> dict[str, Any]:
    view = service.session_view(service.get_session(session_id))
    return {
        "session_id": view["session_id"],
        "original_path": view["original_path"],
        "current_path": view["current_path"],
        "total_cost_usd": view["total_cost_usd"],
        "turns": [
            {"instruction": t["instruction"], "output_path": t["final_path"]}
            | t["summary"]
            for t in view["turns"]
        ],
    }


@server.tool()
def start_session(image_path: str = "", image_base64: str = "") -> dict[str, Any]:
    """Start an editing session from a local image path or a base64 image."""
    if bool(image_path) == bool(image_base64):
        raise ValueError("Provide exactly one of image_path or image_base64")
    data: str | bytes = Path(image_path).expanduser().read_bytes() if image_path else image_base64
    return _summary(service.start_session(data).session_id)


@server.tool()
def edit_image(session_id: str, instruction: str, use_guard: bool = True) -> dict[str, Any]:
    """Apply one natural-language edit to the session's current image."""
    service.edit(session_id, instruction, use_guard)
    return _summary(session_id)


@server.tool()
def get_session_history(session_id: str) -> dict[str, Any]:
    """Return every turn with its drift scores, verdict and output path."""
    return _summary(session_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    args = parser.parse_args()
    server.run(args.transport)


if __name__ == "__main__":
    main()
