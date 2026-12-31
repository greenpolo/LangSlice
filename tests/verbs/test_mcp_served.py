"""The MCP door serves the tools an agent looks with; the rest are methods of
the job in a script. One server holds several brains, and a tool names the one it acts on."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import anyio

from langslice.mcp.server import Session, build_server
from langslice.verbs.events import SERVED
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM


def test_mcp_lists_only_the_looking_tools(images: Path) -> None:
    import langslice

    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM):
        pass
    sessions: dict[str, Session] = {}
    build = build_server(str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
    try:
        listed = {tool.name for tool in anyio.run(build.list_tools)}
        assert listed == {"start_job", "show_stack", *SERVED}
        session = next(iter(sessions.values()))
        assert session.handle.door == "mcp"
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
        with langslice.create_job(folder, pixel_size_um=PIXEL_SIZE_UM):
            pass
    sessions: dict[str, Session] = {}
    build = build_server(atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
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

    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM):
        pass
    sessions: dict[str, Session] = {}
    build = build_server(str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
    try:
        missing = json.loads(_text(anyio.run(build.call_tool, "look", {})))
        assert missing["message"] == "look: mode: Field required. Nothing was done."
        stray = json.loads(_text(anyio.run(build.call_tool, "status", {"bogus": 1})))
        assert (stray["status"], stray["message"]) == (
            "error",
            "status: bogus: Extra inputs are not permitted. Nothing was done.",
        )
        nested = {"mode": "atlas", "positions_mm": [0.1], "cutting_angles": {"bogus": 1}}
        refused = json.loads(_text(anyio.run(build.call_tool, "look", nested)))
        assert refused["message"].startswith("look: cutting_angles.bogus: ")
        numbered = {"mode": "section", "sections": [0]}
        unnamed = json.loads(_text(anyio.run(build.call_tool, "look", numbered)))
        assert unnamed["status"] == "error" and "filename" in unnamed["message"]
        with pytest.raises(ToolFailed, match="Unknown tool: mark_damage"):
            anyio.run(build.call_tool, "mark_damage", {})
    finally:
        for held in sessions.values():
            held.close()


def test_two_brains_share_one_tool_list_and_the_door_logs_its_calls(
    images: Path,
) -> None:
    import langslice

    second = images.parent / "F39"
    shutil.copytree(images, second)
    for folder in (images, second):
        with langslice.create_job(folder, pixel_size_um=PIXEL_SIZE_UM):
            pass
    sessions: dict[str, Session] = {}
    build = build_server(atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
    try:
        before = {tool.name: tool for tool in anyio.run(build.list_tools)}
        anyio.run(build.call_tool, "start_job", {"image_folder": str(images)})
        anyio.run(build.call_tool, "start_job", {"image_folder": str(second)})
        after = {tool.name: tool for tool in anyio.run(build.list_tools)}
        assert before == after
        assert "resolution" in after["look"].inputSchema["properties"]
        assert "sheet" not in after["look"].inputSchema["properties"]
        assert "sheet:" not in str(after["look"].description)
        sized = {"brain": images.name, "mode": "atlas", "positions_mm": [0.1], "resolution": 9000}
        clamped = json.loads(_text(anyio.run(build.call_tool, "look", sized)))
        assert "is outside 128.." in clamped["resolution_note"]
        anyio.run(build.call_tool, "show_stack", {"page": 1, "brain": images.name})
        events = (sessions[images.name].handle.job.folder / "logs" / "events.jsonl").read_text(
            encoding="utf-8"
        )
        logged = [json.loads(line) for line in events.splitlines()]
        names = [line["name"] for line in logged if line["kind"] == "tool_end"]
        assert names[:2] == ["start_job", "look"]
        folder = sessions[images.name].handle.job.folder
        looked = next(
            line for line in logged if line["kind"] == "tool_end" and line["name"] == "look"
        )
        assert looked["views"] and all((folder / view).is_file() for view in looked["views"])
        assert "show_stack" in names
        assert all(line["door"] == "mcp" for line in logged if line["kind"].startswith("tool_"))
    finally:
        for held in sessions.values():
            held.close()


def test_f0049_every_tool_is_listed_before_start_job_and_refused_naming_it() -> None:
    build = build_server(atlas_loader=lambda _name: AllenSlab(), sessions={})
    listed = {tool.name for tool in anyio.run(build.list_tools)}
    assert listed == {"start_job", "show_stack", *SERVED}
    for name, arguments in (
        ("show_stack", {"page": 1}),
        ("status", {}),
        ("look", {"mode": "atlas"}),
    ):
        refused = json.loads(_text(anyio.run(build.call_tool, name, arguments)))
        assert "start_job" in refused["message"]


def test_start_job_on_a_folder_without_a_job_is_refused_saying_how_to_make_one(
    images: Path,
) -> None:
    build = build_server(atlas_loader=lambda _name: AllenSlab(), sessions={})
    refused = json.loads(
        _text(anyio.run(build.call_tool, "start_job", {"image_folder": str(images)}))
    )
    assert "No LangSlice job" in refused["message"] and "create_job" in refused["message"]
    assert not (images / "langslice").exists()
