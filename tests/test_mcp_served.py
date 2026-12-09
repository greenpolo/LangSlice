"""The MCP door serves the tools an agent looks with; the rest are methods of
the job in a script, and the job statement says which is which."""

from __future__ import annotations

from pathlib import Path

import anyio

from langslice.doors.mcp.served import SERVED
from langslice.doors.mcp.server import Session, build_server, mcp_statement
from langslice.job.settings.spec import JobSpec
from tests.deformable_synthetic import SyntheticAtlas
from tests.synthetic_job import PIXEL_SIZE_UM


def no_new_job(folder: str) -> JobSpec:
    """The job exists already: the server never makes one here."""
    raise AssertionError(f"a job was asked for {folder}")


def test_mcp_lists_only_the_looking_tools_and_the_statement_names_them(images: Path) -> None:
    import langslice

    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"):
        pass
    sessions: dict[str, Session] = {}
    build = build_server(
        no_new_job, str(images), atlas_loader=lambda _name: SyntheticAtlas(), sessions=sessions
    )
    try:
        listed = {tool.name for tool in anyio.run(build.list_tools)}
        assert listed == {"start_job", "show_stack", *SERVED}
        session = sessions["job"]
        assert set(session.box.names) == set(SERVED)
        assert set(SERVED) < set(session.tools)
        assert "elastix_affine" in session.tools
        statement = mcp_statement(session)
        assert "Your MCP tools are start_job, show_stack, look, zoom" in statement
        assert "`job.TOOL(...)`" in statement
    finally:
        sessions["job"].close()
