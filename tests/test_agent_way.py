"""How the registration agent works: code mode by default, with the MCP door's
``python`` tools over a kernel of the job's own, or tool mode, LangSlice's tools
alone; and the machine a scripting agent is told it runs on."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import anyio
import pytest

from langslice.core.hardware import machine_words
from langslice.hosts.gui.forms import generator, message

CONNECTORS = Path(__file__).resolve().parents[1] / "connectors"
SYNTHETIC_ATLAS = "tests.synthetic_job:synthetic_atlas"


def _form(**fields: object) -> message.Form:
    return message.Form.model_validate({"folder": "/data/brain", **fields})


def test_code_mode_is_the_form_default_and_its_command_says_nothing() -> None:
    form = _form()
    assert form.agent == "code"
    assert generator.payload()["agent_ways"][0]["name"] == "code"
    made = message.evaluate(form)
    assert not made.problems
    assert "--agent-mode" not in made.text


def test_tool_mode_reaches_the_init_command() -> None:
    made = message.evaluate(_form(agent="tools"))
    assert "--agent-mode tools" in made.text


def test_an_unknown_way_of_working_stops_the_message() -> None:
    made = message.evaluate(_form(agent="telepathy"))
    assert made.text == ""
    assert "Choose how the registration agent works." in made.problems


def test_every_register_brain_skill_launches_the_scripting_agent_in_code_mode() -> None:
    for skill in CONNECTORS.glob("*/skills/register-brain/SKILL.md"):
        rows = [
            line
            for line in skill.read_text(encoding="utf-8").splitlines()
            if line.startswith("| `")
        ]
        code = [line for line in rows if "code mode, the default" in line]
        assert len(code) == 1, skill
        assert "scripting" in code[0].split("|")[1], skill


def test_the_machine_is_named_with_its_cores_and_its_gpu_or_its_lack() -> None:
    words = machine_words()
    assert "CPU cores" in words
    assert "GPU" in words


def _server(folder: Path) -> tuple[Any, dict[str, Any]]:
    from langslice.doors.jobs import read_spec
    from langslice.doors.mcp.server import build_server

    sessions: dict[str, Any] = {}
    server = build_server(
        read_spec,
        str(folder),
        sessions=sessions,
        kernel_python=sys.executable,
        kernel_atlas_loader=SYNTHETIC_ATLAS,
    )
    return server, sessions


def _text(blocks: Any) -> str:
    content = blocks[0] if isinstance(blocks, tuple) else blocks
    return "\n".join(block.text for block in content if getattr(block, "type", "") == "text")


def _images(blocks: Any) -> int:
    content = blocks[0] if isinstance(blocks, tuple) else blocks
    return sum(1 for block in content if getattr(block, "type", "") == "image")


@pytest.mark.parametrize("mode", ["code", "tools"])
def test_only_a_job_in_code_mode_has_the_python_tools(mode: str) -> None:
    from tests.synthetic_job import synthetic_job

    with synthetic_job(agent_mode=mode) as job:
        server, sessions = _server(Path(job.folder))
        try:
            names = {tool.name for tool in anyio.run(server.list_tools)}
        finally:
            for session in sessions.values():
                session.close()
    has = {"python", "python_wait", "python_restart"} <= names
    assert has == (mode == "code")


def test_the_python_tool_keeps_variables_and_returns_what_the_code_drew() -> None:
    from tests.synthetic_job import synthetic_job

    with synthetic_job() as job:
        server, sessions = _server(Path(job.folder))
        try:
            first = anyio.run(server.call_tool, "python", {"code": "n = 20\nprint('hello')\nn + 1"})
            assert '"printed": "hello\\n"' in _text(first)
            assert '"value": "21"' in _text(first)
            drawn = anyio.run(
                server.call_tool,
                "python",
                {
                    "code": "import numpy as np\n"
                    "job.look(mode='section', sections=['s0.png'])\n"
                    "job.pictures.show(np.full((n, 20), 128, np.uint8))"
                },
            )
            assert _images(drawn) == 2
            failed = anyio.run(server.call_tool, "python", {"code": "1 / 0"})
            assert "ZeroDivisionError" in _text(failed)
            fresh = anyio.run(server.call_tool, "python_restart", {})
            assert "fresh kernel" in _text(fresh)
            gone = anyio.run(server.call_tool, "python", {"code": "'n' in dir()"})
            assert '"value": "False"' in _text(gone)
        finally:
            for session in sessions.values():
                session.close()


def test_code_still_running_is_waited_for_and_a_dead_kernel_is_reported() -> None:
    from tests.synthetic_job import synthetic_job

    with synthetic_job() as job:
        server, sessions = _server(Path(job.folder))
        try:
            slow = {"code": "import time\ntime.sleep(3)\n'slept'", "wait_s": 0.5}
            assert '"status": "running"' in _text(anyio.run(server.call_tool, "python", slow))
            busy = anyio.run(server.call_tool, "python", {"code": "1"})
            assert '"status": "busy"' in _text(busy)
            waited = anyio.run(server.call_tool, "python_wait", {"wait_s": 30})
            assert "slept" in _text(waited)
            died = anyio.run(server.call_tool, "python", {"code": "import os\nos._exit(3)"})
            assert "The kernel stopped" in _text(died)
            again = anyio.run(server.call_tool, "python", {"code": "2 + 2"})
            assert '"value": "4"' in _text(again)
        finally:
            for session in sessions.values():
                session.close()


def test_launch_picks_the_subagent_from_the_job_and_tool_mode_refuses_scripting() -> None:
    from langslice.doors.commands.job.calls import launch
    from tests.deformable_synthetic import SyntheticAtlas
    from tests.synthetic_job import synthetic_job

    with synthetic_job(agent_mode="tools") as job:
        folder = str(job.folder)
        loader = SyntheticAtlas
        made = launch(folder, [], atlas_loader=lambda _name: loader())
        assert made.result["role"] == "register"
        refused = launch(folder, ["--role", "register-scripting"])
        assert not refused.ok
