"""The MCP door serves the tools an agent looks with; the rest are methods of
the job in a script. One server holds several brains, and a tool names the one it acts on."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import anyio

from langslice.job.settings.spec import JobSpec
from langslice.mcp.server import Session, build_server
from langslice.verbs.served import SERVED
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM


def no_new_job(folder: str) -> JobSpec:
    """The job exists already: the server never makes one here."""
    raise AssertionError(f"a job was asked for {folder}")


def test_mcp_lists_only_the_looking_tools(images: Path) -> None:
    import langslice

    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"):
        pass
    sessions: dict[str, Session] = {}
    build = build_server(
        no_new_job, str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions
    )
    try:
        listed = {tool.name for tool in anyio.run(build.list_tools)}
        assert listed == {"start_job", "show_stack", *SERVED}
        session = next(iter(sessions.values()))
        assert set(session.box.names) == set(SERVED)
        assert set(SERVED) < set(session.tools)
        assert "mark_damage" in session.tools
    finally:
        for held in sessions.values():
            held.close()


def _text(blocks: object) -> str:
    listed = blocks if isinstance(blocks, list) else [blocks]
    return " ".join(str(getattr(block, "text", "")) for block in listed)


def test_one_server_holds_two_brains_and_each_call_names_one(images: Path) -> None:
    import langslice

    second = images.parent / "F38"
    shutil.copytree(images, second)
    for folder in (images, second):
        with langslice.create_job(folder, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"):
            pass
    sessions: dict[str, Session] = {}
    build = build_server(no_new_job, atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
    try:
        first_reply = anyio.run(build.call_tool, "start_job", {"image_folder": str(images)})
        assert f"Brain {images.name} opened" in _text(first_reply)
        second_reply = _text(anyio.run(build.call_tool, "start_job", {"image_folder": str(second)}))
        assert 'pass brain="F38"' in second_reply
        assert sorted(sessions) == sorted([images.name, "F38"])
        tools = {tool.name: tool for tool in anyio.run(build.list_tools)}
        assert "brain" in tools["status"].inputSchema["properties"]
        unnamed = json.loads(_text(anyio.run(build.call_tool, "status", {})))
        assert "Several brains are open" in unnamed["message"]
        named = _text(anyio.run(build.call_tool, "status", {"brain": "F38"}))
        assert "3 sections, none placed yet" in named
    finally:
        for held in sessions.values():
            held.close()


def test_a_call_is_checked_against_its_schema_and_a_stray_argument_refused_by_the_toolbox(
    images: Path,
) -> None:
    import pytest

    import langslice
    from langslice.mcp.server import ToolFailed

    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"):
        pass
    sessions: dict[str, Session] = {}
    build = build_server(
        no_new_job, str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions
    )
    try:
        with pytest.raises(ToolFailed, match="Error executing tool look: 1 validation error"):
            anyio.run(build.call_tool, "look", {})
        stray = json.loads(_text(anyio.run(build.call_tool, "status", {"bogus": 1})))
        assert (stray["error"], stray["problems"][0]["unknown"]) == ("BAD_ARGUMENT", ["bogus"])
        nested = {"mode": "atlas", "positions_mm": [0.1], "cutting_angles": {"bogus": 1}}
        refused = json.loads(_text(anyio.run(build.call_tool, "look", nested)))
        assert refused["problems"][0]["argument"] == "cutting_angles"
        numbered = json.loads(_text(anyio.run(build.call_tool, "set_landmarks", {"section": 0})))
        assert numbered["error"] == "NOT_FOUND"
        with pytest.raises(ToolFailed, match="Unknown tool: mark_damage"):
            anyio.run(build.call_tool, "mark_damage", {})
    finally:
        for held in sessions.values():
            held.close()


def test_brains_with_other_picture_sizes_share_one_tool_list_and_the_door_logs_its_calls(
    images: Path,
) -> None:
    import langslice

    second = images.parent / "F39"
    shutil.copytree(images, second)
    for folder, size in ((images, "medium"), (second, "auto")):
        with langslice.create_job(
            folder, pixel_size_um=PIXEL_SIZE_UM, preprocess="none", image_resolution=size
        ):
            pass
    sessions: dict[str, Session] = {}
    build = build_server(no_new_job, atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
    try:
        anyio.run(build.call_tool, "start_job", {"image_folder": str(images)})
        before = {tool.name: tool for tool in anyio.run(build.list_tools)}
        assert "resolution" not in before["look"].inputSchema["properties"]
        anyio.run(build.call_tool, "start_job", {"image_folder": str(second)})
        after = {tool.name: tool for tool in anyio.run(build.list_tools)}
        assert "resolution" in after["look"].inputSchema["properties"]
        sized = {"brain": images.name, "mode": "atlas", "positions_mm": [0.1], "resolution": 512}
        refused = json.loads(_text(anyio.run(build.call_tool, "look", sized)))
        assert refused["problems"][0]["unknown"] == ["resolution"]
        anyio.run(build.call_tool, "show_stack", {"page": 1, "brain": images.name})
        events = (sessions[images.name].job.folder / "logs" / "events.jsonl").read_text(
            encoding="utf-8"
        )
        logged = [json.loads(line) for line in events.splitlines()]
        names = [line["name"] for line in logged if line["kind"] == "tool_end"]
        assert names[:2] == ["start_job", "look"]
        assert "show_stack" in names
        assert all(line["door"] == "mcp" for line in logged if line["kind"].startswith("tool_"))
    finally:
        for held in sessions.values():
            held.close()


def test_f0049_every_tool_is_listed_before_start_job_and_refused_naming_it() -> None:
    build = build_server(no_new_job, atlas_loader=lambda _name: AllenSlab(), sessions={})
    listed = {tool.name for tool in anyio.run(build.list_tools)}
    assert listed == {"start_job", "show_stack", *SERVED}
    for name, arguments in (
        ("show_stack", {"page": 1}),
        ("status", {}),
        ("submit", {"summary": "x", "notes": [], "interval_breaks": []}),
    ):
        refused = json.loads(_text(anyio.run(build.call_tool, name, arguments)))
        assert "start_job" in refused["message"]


def test_f0054_a_brain_already_written_to_asks_for_no_opening_page_again(images: Path) -> None:
    import langslice
    from tests.allen_slab import allen_slab
    from tests.slab_job import POSITIONS

    with langslice.create_job(
        images, pixel_size_um=PIXEL_SIZE_UM, preprocess="none", tasks=["position"]
    ):
        pass
    with langslice.open_job(str(images), atlas_loader=allen_slab) as job:
        placed = job.write([job.section(name).placed_at(mm) for name, mm in POSITIONS.items()])
        assert placed.ok, placed
    sessions: dict[str, Session] = {}
    build = build_server(
        no_new_job, str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions
    )
    try:
        anyio.run(build.call_tool, "start_job", {"image_folder": str(images)})
        reply = _text(
            anyio.run(
                build.call_tool, "submit", {"summary": "x", "notes": [], "interval_breaks": []}
            )
        )
        assert "Read every opening page" not in reply
    finally:
        for held in sessions.values():
            held.close()
