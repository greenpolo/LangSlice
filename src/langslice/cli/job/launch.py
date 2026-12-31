"""``langslice job FOLDER launch``: the launch prompt, with the agent's environment made."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from langslice.cli.job import environment
from langslice.job import library_copy
from langslice.job.folder.layout import JobLayout
from langslice.runtime.machine import machine_words
from langslice.runtime.slots import gpu_slots
from langslice.verbs.events import MCP_TOOLS
from langslice.verbs.prompt import Brain, folder_slots, launch_text, scripting
from langslice.verbs.reference_card import write_engine_notes

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.mcp.server import Session

ROLE = "register"

_NUMBERED = re.compile(r"^(\d{6})_")


def start_folder(session: Session) -> str:
    """The folder a brain's ``start_job`` names: its image folder, or its job folder when the job
    sits elsewhere (``--job-dir``) or the image folder finds another job."""
    from langslice.job.folder.opening import find

    handle = session.handle
    try:
        if Path(find(str(handle.workspace.image_folder))) == Path(handle.job.folder):
            return str(handle.workspace.image_folder)
    except (LookupError, OSError, ValueError):
        pass
    return str(handle.job.folder)


def launch_prompt(
    folders: Sequence[str | Path],
    own: JobLayout,
    *,
    project: str = "",
    notes: Mapping[str, str] | None = None,
    instructions: str = "",
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    library: str | Path | None = None,
) -> str:
    """The prompt that launches a registering agent on its brains' job *folders*, each named as
    the MCP server names it when opened in this order.

    *own* is the agent's own folder: its Python environment (made first when missing), scripts
    and scratch. *notes* adds to each brain's notes, by its job folder's name. *library* is the
    agent's own copy of the library (:func:`langslice.job.library_copy.make_copy`), which the
    prompt then names and each brain's job folder records. ``ImportError`` without the MCP
    package; ``OSError`` or ``subprocess.SubprocessError`` when the environment cannot be made;
    ``NoJob`` for a folder without a job.
    """
    from langslice.mcp.server import Brains, open_folder

    for part in (Path(own.folder) / "scripts", Path(own.folder) / "scratch"):
        part.mkdir(parents=True, exist_ok=True)
    environment.ensure(own)
    environment.write_paths(own)
    brains = Brains({})
    try:
        for folder in folders:
            write_engine_notes(Path(folder))
            brains.add(open_folder(str(folder), atlas_loader))
            if library is not None:
                library_copy.record_copy(folder, Path(library).parent)
        held = [
            Brain(
                name=name,
                start_folder=start_folder(session),
                layout=session.handle.job.layout,
                spec=session.handle.job.spec,
                state=session.handle.job.state,
                workspace=session.handle.workspace,
                max_resolution=session.handle.run.max_view_edge,
                notes=(notes or {}).get(Path(folder).name, ""),
            )
            for (name, session), folder in zip(brains.held.items(), folders, strict=True)
        ]
        scripts = scripting(several=len(held) > 1, library=library is not None).format(
            **folder_slots(own.folder, held[0].layout.folder),
            library=library,
            python=environment.python_of(environment.env_dir(own)),
            machine=machine_words(),
            slots=gpu_slots(),
        )
        return launch_text(
            held, served=MCP_TOOLS, scripts=scripts, project=project, instructions=instructions
        )
    finally:
        for session in brains.held.values():
            session.close()


def save(layout: JobLayout, role: str, text: str) -> Path:
    """Save *text* exactly in ``logs/launches/<next six-digit number>_<role>.md``."""
    folder = layout.launches_dir
    folder.mkdir(parents=True, exist_ok=True)
    taken = [
        int(match.group(1)) for path in folder.iterdir() if (match := _NUMBERED.match(path.name))
    ]
    number = max(taken, default=0) + 1
    while True:
        path = folder / f"{number:06d}_{role}.md"
        try:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(text)
        except FileExistsError:
            number += 1
            continue
        return path
