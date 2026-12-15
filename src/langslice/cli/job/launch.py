"""``langslice job FOLDER launch``: the launch prompt."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langslice.cli.job import environment
from langslice.job.folder.layout import JobLayout
from langslice.runtime.machine import machine_words
from langslice.runtime.slots import gpu_slots
from langslice.verbs.descriptions.door_text import (
    SCRIPTING,
)
from langslice.verbs.library_reference import write_library

ROLE = "register"

_NUMBERED = re.compile(r"^(\d{6})_")


@dataclass
class Launch:
    """One launch prompt: its role and its text."""

    role: str
    prompt: str


def resolution_range(opened: Any) -> dict[str, int]:
    """``look``'s ``resolution`` range on this door: the smallest, the largest and what 0 gives."""
    from langslice.core.pictures.sizes import (
        AUTO_RESOLUTION,
        MIN_RESOLUTION,
        PICTURE_EDGES,
    )

    return {
        "min": MIN_RESOLUTION,
        "max": int(opened.max_view_edge),
        "default": PICTURE_EDGES[AUTO_RESOLUTION][1],
    }


def facts(opened: Any) -> dict[str, Any]:
    """The CLI job's viewer and ``look`` resolution range, as ``init`` reports them."""
    return {
        "viewer": opened.viewer or "claude",
        "resolution": resolution_range(opened),
    }


def role_line(folder: str) -> str:
    """The launch prompt's first line."""
    return (
        f"Register the brain in job folder {folder}. Call "
        f'start_job(image_folder="{folder}") first: it opens the job and gives you '
        "its tools."
    )


def register_prompt(
    job_folder: Path,
    *,
    atlas_loader: Callable[[str], object] | None = None,
) -> str:
    """The prompt that launches the registering agent on a job.

    It is the MCP job statement with the paragraph on scripts after its opening's. The job's own
    Python environment is made first when missing. ``ImportError`` when the MCP package is missing;
    ``OSError`` or ``subprocess.SubprocessError`` when the environment cannot be made.
    """
    layout = JobLayout(job_folder)
    environment.ensure(layout)
    write_library(layout.folder)
    python = environment.python_of(environment.env_dir(layout))
    paragraph = SCRIPTING.format(
        folder=layout.folder,
        python=python,
        install=environment.install_command(layout),
        machine=machine_words(),
        slots=gpu_slots(),
    )
    return mcp_prompt(job_folder, atlas_loader, scripting=paragraph)


def mcp_prompt(job_folder: Path, atlas_loader: Any = None, *, scripting: str = "") -> str:
    """The MCP part of the prompt for the job in *job_folder*, with the *scripting* paragraph."""
    from langslice.mcp.server import mcp_statement, open_folder

    def no_job(path: str) -> Any:
        raise ValueError(f"No LangSlice job in {path}")

    session = open_folder(str(job_folder), no_job, atlas_loader)
    try:
        image_folder = str(session.ctx.image_folder)
        folder = image_folder
        try:
            from langslice.verbs.jobs import find

            if Path(find(image_folder)) != Path(session.job.folder):
                folder = str(session.job.folder)
        except (LookupError, OSError, ValueError):
            folder = str(session.job.folder)
        statement = mcp_statement(session, scripting=scripting)
        return role_line(folder) + "\n\n" + statement
    finally:
        session.close()


def save(layout: Any, role: str, prompt: str) -> Path:
    """Save *prompt* exactly in ``logs/launches/<next six-digit number>_<role>.md``."""
    folder: Path = layout.launches_dir
    folder.mkdir(parents=True, exist_ok=True)
    taken = [
        int(match.group(1)) for path in folder.iterdir() if (match := _NUMBERED.match(path.name))
    ]
    number = max(taken, default=0) + 1
    while True:
        path = folder / f"{number:06d}_{role}.md"
        try:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(prompt)
        except FileExistsError:
            number += 1
            continue
        return path


def write_tools(folder: Path, box: Any) -> Path | None:
    """Write ``TOOLS.md`` for the toolbox *box* of the job in *folder*; its path, or None."""
    import logging

    from langslice.cli.job.catalog import tools_text
    from langslice.verbs.reference_card import TOOLS_FILE

    path = Path(folder) / TOOLS_FILE
    try:
        content = tools_text(str(folder), list(box.names), box.variant)
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write(content)
    except Exception:
        logging.getLogger(__name__).warning("Could not write %s", path, exc_info=True)
        return None
    return path
