"""F0030: Antigravity holds 24 MB of pictures per conversation, so its door sends smaller JPEGs
and says how much of the budget is used; any other host gets the pictures it always got."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anyio
from mcp.types import ImageContent, TextContent

import langslice
from langslice.mcp.server import is_antigravity
from langslice.mcp.server import Session, build_server
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS


def pictures_of(client: str, images: Path, arguments: dict[str, Any]) -> tuple[list[Any], str]:
    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM):
        pass
    sessions: dict[str, Session] = {}
    server = build_server(str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
    server.client = client
    try:
        blocks = anyio.run(
            server.call_tool, "look", {"mode": "section", "sections": list(POSITIONS), **arguments}
        )
        blocks = list(blocks[0] if isinstance(blocks, tuple) else blocks)
        status = anyio.run(server.call_tool, "status", {})
        status = list(status[0] if isinstance(status, tuple) else status)
        texts = " ".join(b.text for b in blocks + status if isinstance(b, TextContent))
        return [b for b in blocks if isinstance(b, ImageContent)], texts
    finally:
        for held in sessions.values():
            held.close()


def edges(images: Path) -> list[int | None]:
    """The long edge each saved picture of the job at *images* was asked to draw at."""
    lines = (images / "langslice" / "views.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["recipe"]["args"]["long_edge"] for line in lines]


def test_f0030_antigravity_gets_smaller_jpegs_and_the_budget_line(images: Path) -> None:
    assert is_antigravity("antigravity-client") and is_antigravity("agy")
    assert not is_antigravity("claude-code")
    other, other_text = pictures_of("claude-code", images, {})
    assert edges(images) == [None] * len(POSITIONS)
    agy, agy_text = pictures_of("antigravity-client", images, {})
    assert other and agy
    assert edges(images)[len(POSITIONS) :] == [512] * len(POSITIONS)
    assert sum(len(b.data) for b in agy) < sum(len(b.data) for b in other)
    assert "Picture budget" in agy_text and "of 24 MB" in agy_text
    assert "Picture budget" not in other_text


def test_f0030_a_resolution_the_agent_asks_for_is_kept(images: Path) -> None:
    pictures_of("antigravity-client", images, {"resolution": 600})
    assert edges(images) == [600] * len(POSITIONS)


def test_f0030_the_antigravity_plugin_starts_the_server_as_antigravity() -> None:
    config = json.loads(
        (
            Path(__file__).resolve().parents[2] / "connectors" / "antigravity" / "mcp_config.json"
        ).read_text(encoding="utf-8")
    )
    args = config["mcpServers"]["mcp"]["args"]
    harness = args[args.index("--harness") + 1]
    assert build_server(harness=harness).antigravity
    assert not build_server().antigravity
