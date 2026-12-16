"""F0030: Antigravity holds 24 MB of pictures per conversation, so its door sends smaller JPEGs
and says how much of the budget is used; any other host gets the pictures it always got."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
from mcp.types import ImageContent, TextContent

import langslice
import langslice.core.pictures.look as look_module
from langslice.job.settings.spec import JobSpec
from langslice.mcp.budget import is_antigravity
from langslice.mcp.server import Session, build_server
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS


def no_new_job(folder: str) -> JobSpec:
    raise AssertionError(f"a job was asked for {folder}")


def pictures_of(
    client: str, images: Path, arguments: dict[str, Any], edges: list[int]
) -> tuple[list[Any], str]:
    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"):
        pass
    sessions: dict[str, Session] = {}
    server = build_server(
        no_new_job, str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions
    )
    server.client = client
    real = look_module.picture_edge

    def spy(*args: Any, **kwargs: Any) -> int:
        edges.append(real(*args, **kwargs))
        return edges[-1]

    look_module.picture_edge = spy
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
        look_module.picture_edge = real
        for held in sessions.values():
            held.close()


def test_f0030_antigravity_gets_smaller_jpegs_and_the_budget_line(images: Path) -> None:
    assert is_antigravity("antigravity-client") and is_antigravity("agy")
    assert not is_antigravity("claude-code")
    other_edges: list[int] = []
    agy_edges: list[int] = []
    other, other_text = pictures_of("claude-code", images, {}, other_edges)
    agy, agy_text = pictures_of("antigravity-client", images, {}, agy_edges)
    assert other and agy
    assert agy_edges == [edge // 2 for edge in other_edges]
    assert sum(len(b.data) for b in agy) < sum(len(b.data) for b in other)
    assert "Picture budget" in agy_text and "of 24 MB" in agy_text
    assert "Picture budget" not in other_text


def test_f0030_a_resolution_the_agent_asks_for_is_kept(images: Path) -> None:
    default_edges: list[int] = []
    asked_edges: list[int] = []
    pictures_of("antigravity-client", images, {}, default_edges)
    pictures_of("antigravity-client", images, {"resolution": 600}, asked_edges)
    assert asked_edges != default_edges
    assert all(edge > default_edges[0] for edge in asked_edges)


def test_f0030_the_antigravity_plugin_starts_the_server_as_antigravity() -> None:
    import json

    from langslice.mcp.server import build_server

    config = json.loads(
        (
            Path(__file__).resolve().parents[2] / "connectors" / "antigravity" / "mcp_config.json"
        ).read_text(encoding="utf-8")
    )
    args = config["mcpServers"]["mcp"]["args"]
    harness = args[args.index("--harness") + 1]
    assert build_server(no_spec, harness=harness).antigravity
    assert not build_server(no_spec).antigravity


def no_spec(folder: str) -> Any:
    """A spec maker the door never calls before a job is opened."""
    raise AssertionError(folder)
