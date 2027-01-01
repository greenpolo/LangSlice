"""One registration through the MCP door: ``start_job``, ``show_stack``, ``look`` and ``status``
called by name as a host calls them, and the writes and ``submit`` made by an agent's script on
the library in a process of its own."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import anyio
from mcp.types import ImageContent, TextContent

import langslice
from langslice.mcp.server import Session, build_server
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = """
import langslice
from tests.allen_slab import allen_slab
from tests.slab_job import POSITIONS, moved_placement

with langslice.open_job({folder!r}, atlas_loader=allen_slab) as job:
    assert job.write([job.section(name).placed_at(mm) for name, mm in POSITIONS.items()]).ok
    turned = [job.section(name).transform_from(moved_placement(job.section(name), rotate_deg=1.0))
              for name in POSITIONS]
    assert job.write(turned).ok
    {last}
"""


def script(folder: str, last: str = "") -> str:
    """Run the agent's script for the job in *folder*, ending with *last*; what it printed."""
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(folder=folder, last=last)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
        timeout=300,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip()


def test_a_host_registers_a_brain_through_the_mcp_door_to_submit(images: Path) -> None:
    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, tasks=["position", "transform"]):
        pass
    sessions: dict[str, Session] = {}
    server = build_server(str(images), atlas_loader=lambda _name: AllenSlab(), sessions=sessions)
    session = next(iter(sessions.values()))

    def called(name: str, arguments: dict[str, object]) -> list[object]:
        return list(anyio.run(server.call_tool, name, arguments))

    def reply(blocks: list[object]) -> dict[str, object]:
        return json.loads(next(block.text for block in blocks if isinstance(block, TextContent)))

    try:
        folder = str(session.handle.job.folder)
        opened = called("start_job", {"image_folder": str(images)})
        assert all(isinstance(block, TextContent) for block in opened)
        assert "show_stack" in str(opened)
        called("show_stack", {"page": 1})
        for page in range(2, len(session.pages) + 1):
            called("show_stack", {"page": page})
        looked = called("look", {"mode": "section", "sections": list(POSITIONS)})
        assert any(isinstance(block, ImageContent) for block in looked)
        assert "status" not in reply(looked) and reply(looked)["pictures"]
        assert script(folder) == ""
        rows = reply(called("status", {}))["rows"]
        assert isinstance(rows, list)
        assert {row["id"]: row["position_mm"] for row in rows} == {
            name.removesuffix(".png"): mm for name, mm in POSITIONS.items()
        }
        summary = 'print(job.submit(summary="Registered.", notes=[], interval_breaks=[]).summary)'
        assert script(folder, summary) == "Registered."
        registration = json.loads(Path(folder, "registration.json").read_text(encoding="utf-8"))
        assert registration["submitted"] is True
        assert len(registration["sections"]) == len(POSITIONS)
    finally:
        session.handle.close()
