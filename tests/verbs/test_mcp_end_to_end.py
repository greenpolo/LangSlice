"""One registration through the MCP door: ``start_job``, ``look``, a write made by a script on
the library, and ``submit``, each called by name as a host calls it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import anyio
from mcp.types import ImageContent, TextContent

import langslice
from langslice.job.settings.spec import JobSpec
from langslice.mcp.server import Session, build_server
from tests.deformable_synthetic import SyntheticAtlas
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS

WRITES_THE_REGISTRATION = """
import langslice
from tests.synthetic_job import POSITIONS, synthetic_atlas

with langslice.open_job({folder!r}, atlas_loader=synthetic_atlas) as job:
    placed = job.write([job.section(name).placed_at(mm) for name, mm in POSITIONS.items()])
    assert placed.ok, placed
    turned = job.write([job.section(name).adjusted(rotate_deg=1.0) for name in POSITIONS])
    assert turned.ok, turned
"""


def no_new_job(folder: str) -> JobSpec:
    raise AssertionError(f"a job was asked for {folder}")


def called(server: Any, name: str, arguments: dict[str, Any]) -> list[Any]:
    blocks = anyio.run(server.call_tool, name, arguments)
    return list(blocks[0] if isinstance(blocks, tuple) else blocks)


def reply_of(blocks: list[Any]) -> dict[str, Any]:
    texts = [block.text for block in blocks if isinstance(block, TextContent)]
    return json.loads(texts[0])


def test_a_host_registers_a_brain_through_the_mcp_door_to_submit(images: Path) -> None:
    with langslice.create_job(
        images, pixel_size_um=PIXEL_SIZE_UM, preprocess="none", tasks=["position", "transform"]
    ):
        pass
    sessions: dict[str, Session] = {}
    server = build_server(
        no_new_job, str(images), atlas_loader=lambda _name: SyntheticAtlas(), sessions=sessions
    )
    try:
        folder = str(next(iter(sessions.values())).job.folder)
        opened = called(server, "start_job", {"image_folder": str(images)})
        assert opened and all(isinstance(block, TextContent) for block in opened)
        assert "show_stack" in " ".join(block.text for block in opened)
        called(server, "show_stack", {"page": 1})
        pages = len(next(iter(sessions.values())).pages)
        for page in range(2, pages + 1):
            called(server, "show_stack", {"page": page})
        looked = called(server, "look", {"mode": "section", "sections": list(POSITIONS)})
        assert any(isinstance(block, ImageContent) for block in looked)
        assert reply_of(looked)["status"] == "ok"
        early = reply_of(
            called(server, "submit", {"summary": "Too early.", "notes": [], "interval_breaks": []})
        )
        assert early["error"] == "GATE_REFUSED"
        assert early["missing_ids"] == ["s0", "s1", "s2"]
        repo = str(Path(__file__).resolve().parents[2])
        done = subprocess.run(
            [sys.executable, "-c", WRITES_THE_REGISTRATION.format(folder=folder)],
            capture_output=True,
            text=True,
            cwd=repo,
            check=False,
            timeout=300,
            env={**os.environ, "PYTHONPATH": repo},
        )
        assert done.returncode == 0, done.stderr[-2000:]
        rows = reply_of(called(server, "status", {}))["rows"]
        assert {row["id"]: row["position_mm"] for row in rows} == {
            name.removesuffix(".png"): mm for name, mm in POSITIONS.items()
        }
        submitted = reply_of(
            called(server, "submit", {"summary": "Registered.", "notes": [], "interval_breaks": []})
        )
        assert submitted["status"] == "ok", submitted
        assert next(iter(sessions.values())).state.submitted
    finally:
        next(iter(sessions.values())).close()
