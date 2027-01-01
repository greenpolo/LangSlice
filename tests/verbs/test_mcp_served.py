"""The MCP door serves the tools an agent looks with; the rest are methods of the job in a
script. One server holds several brains and a tool names the one it acts on; a call is checked
against its schema; ``status`` sends what the agent acts on in short names; and Antigravity,
which holds 24 MB of pictures per conversation, gets smaller JPEGs and the budget used."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.types import ImageContent, TextContent

import langslice
from langslice.mcp.server import Door, Session, ToolFailedError, build_server
from langslice.verbs.events import MCP_TOOLS
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, TRUE_PLACEMENT

ROOT = Path(__file__).resolve().parents[2]
SHARED_START = "hbp-00173_262__"


def sent(door: Door, name: str, arguments: dict[str, Any]) -> tuple[str, list[Any]]:
    """The text tool *name* answered with, and every block it sent."""
    blocks = list(anyio.run(door.call_tool, name, arguments))
    return " ".join(block.text for block in blocks if isinstance(block, TextContent)), blocks


def called(door: Door, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The JSON reply of tool *name*."""
    blocks = anyio.run(door.call_tool, name, arguments)
    return json.loads(next(block.text for block in blocks if isinstance(block, TextContent)))


def on_slab(brains: list[Path]) -> tuple[Door, dict[str, Session]]:
    for folder in brains:
        with langslice.create_job(folder, pixel_size_um=PIXEL_SIZE_UM):
            pass
    sessions: dict[str, Session] = {}
    return build_server(atlas_loader=lambda _name: AllenSlab(), sessions=sessions), sessions


@pytest.fixture
def door(images: Path) -> Iterator[tuple[Door, Session]]:
    """The door holding the slab job on *images*, its files named with a scanner's shared start."""
    for name in POSITIONS:
        (images / name).rename(images / f"{SHARED_START}{name}")
    made, sessions = on_slab([images])
    sent(made, "start_job", {"image_folder": str(images)})
    yield made, sessions[images.name]
    sessions[images.name].handle.close()


def test_every_tool_is_listed_before_start_job_and_refused_naming_it(images: Path) -> None:
    empty = build_server(atlas_loader=lambda _name: AllenSlab(), sessions={})
    assert [tool.name for tool in anyio.run(empty.list_tools)] == list(MCP_TOOLS)
    for name, arguments in (("show_stack", {"page": 1}), ("status", {}), ("look", {})):
        assert "start_job" in called(empty, name, arguments)["message"]
    refused = called(empty, "start_job", {"image_folder": str(images)})["message"]
    assert "No LangSlice job" in refused and "create_job" in refused
    assert not (images / "langslice").exists()
    with pytest.raises(ToolFailedError, match="Unknown tool: mark_damage"):
        anyio.run(empty.call_tool, "mark_damage", {})


def test_one_server_holds_two_brains_each_call_names_one_and_the_door_logs_its_calls(
    images: Path,
) -> None:
    second = images.parent / "F38"
    shutil.copytree(images, second)
    door, sessions = on_slab([images, second])
    before = anyio.run(door.list_tools)
    assert (
        f"Brain {images.name} opened" in sent(door, "start_job", {"image_folder": str(images)})[0]
    )
    assert 'pass brain="F38"' in sent(door, "start_job", {"image_folder": str(second)})[0]
    assert sorted(sessions) == sorted([images.name, "F38"])
    tools = {tool.name: tool for tool in anyio.run(door.list_tools)}
    assert list(tools.values()) == before and "brain" in tools["status"].inputSchema["properties"]
    assert "Several brains are open" in called(door, "status", {})["message"]
    assert "3 sections, none placed yet" in called(door, "status", {"brain": "F38"})["note"]
    sized = {"brain": images.name, "mode": "atlas", "positions_mm": [0.1], "resolution": 9000}
    assert "is outside 128.." in called(door, "look", sized)["resolution_note"]
    sent(door, "show_stack", {"page": 1, "brain": images.name})
    folder = sessions[images.name].handle.job.folder
    logged = [
        json.loads(line) for line in (folder / "logs" / "events.jsonl").read_text().splitlines()
    ]
    ended = [line for line in logged if line["kind"] == "tool_end"]
    assert [line["name"] for line in ended] == ["start_job", "look", "show_stack"]
    assert all((folder / view).is_file() for view in ended[1]["views"]) and ended[1]["views"]
    assert all(line["door"] == "mcp" for line in logged if line["kind"].startswith("tool_"))


@pytest.mark.parametrize(
    ("name", "arguments", "said"),
    [
        ("look", {}, "look: mode: Field required. Nothing was done."),
        (
            "status",
            {"bogus": 1},
            "status: bogus: Extra inputs are not permitted. Nothing was done.",
        ),
        ("look", {"mode": "atlas", "cutting_angles": {"bogus": 1}}, "look: cutting_angles.bogus: "),
        ("look", {"mode": "section", "sections": [0]}, "filename"),
    ],
)
def test_a_call_is_checked_against_its_schema(
    door: tuple[Door, Session], name: str, arguments: dict[str, Any], said: str
) -> None:
    reply = called(door[0], name, arguments)
    assert reply["status"] == "error" and said in reply["message"]


def test_status_is_one_line_until_placed_then_rows_by_short_name_without_defaults(
    door: tuple[Door, Session],
) -> None:
    server, session = door
    assert set(called(server, "status", {})) >= {"note", "cutting_angles_deg"}
    job, first = session.handle, f"{SHARED_START}s0.png"
    assert job.write([job.section(first).placed_at(0.7)]).ok
    assert job.write([job.section(first).transform_from(TRUE_PLACEMENT)]).ok
    linear = job.section(first).native_xy(warp="linear")
    assert job.write([job.section(first).deformation_from(linear + 0.5)]).ok
    reply = called(server, "status", {})
    assert "note" not in reply
    assert reply["rows"][0] == {
        "id": "s0",
        "position_mm": 0.7,
        "delta_to_next_mm": pytest.approx(0.275),
        "transform": "script",
        "deformation": "script",
    }
    assert [row["id"] for row in reply["rows"]] == ["s0", "s1", "s2"]


def test_antigravity_gets_smaller_jpegs_at_half_the_edge_and_the_budget_line(
    door: tuple[Door, Session], images: Path
) -> None:
    config = json.loads((ROOT / "connectors/antigravity/mcp_config.json").read_text())
    arguments = config["mcpServers"]["mcp"]["args"]
    assert build_server(harness=arguments[arguments.index("--harness") + 1]).antigravity
    server, _session = door
    assert not server.antigravity
    pictures: dict[str, list[Any]] = {}
    look = {"mode": "section", "sections": ["s0", "s1", "s2"]}
    for client, asked in (("claude-code", 0), ("antigravity-client", 0), ("agy", 600)):
        server.client = client
        looked, pictures[client] = sent(server, "look", {**look, "resolution": asked})
        budget = sent(server, "status", {})[0]
        assert ("of 24 MB used" in looked + budget) is (client != "claude-code")
    lines = (images / "langslice" / "views.jsonl").read_text(encoding="utf-8").splitlines()
    edges = [json.loads(line)["recipe"]["args"]["long_edge"] for line in lines]
    assert edges == [None] * 3 + [512] * 3 + [600] * 3
    size = {
        client: sum(len(block.data) for block in blocks if isinstance(block, ImageContent))
        for client, blocks in pictures.items()
    }
    assert 0 < size["antigravity-client"] < size["claude-code"]
