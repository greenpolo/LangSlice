"""``langslice job FOLDER launch``: the launch prompt."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.cli.job import environment
from langslice.job import library_copy
from langslice.job.folder.layout import JobLayout
from langslice.runtime.machine import machine_words
from langslice.runtime.slots import gpu_slots
from langslice.verbs.descriptions.door_text import (
    BRAIN_NOTES,
    BRAIN_STATUS,
    BRAINS_ROLE,
    MCP_SERVED,
    ONE_ROLE,
    PERSON_INSTRUCTIONS,
    opening_line,
    review_lines,
    scripting,
    status_and_notes,
    untouched,
)
from langslice.verbs.descriptions.statement import StatementFacts, statement
from langslice.verbs.library_reference import write_library

if TYPE_CHECKING:
    from langslice.mcp.server import Session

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


def start_folder(session: Session) -> str:
    """The folder a brain's ``start_job`` names: its image folder, or its job folder when the job
    sits elsewhere (``--job-dir``) or the image folder finds another job."""
    from langslice.verbs.jobs import find

    try:
        if Path(find(str(session.ctx.image_folder))) == Path(session.job.folder):
            return str(session.ctx.image_folder)
    except (LookupError, OSError, ValueError):
        pass
    return str(session.job.folder)


def statement_facts(session: Session) -> StatementFacts:
    """The facts of a brain's job statement as the MCP door states them."""
    return StatementFacts.from_run(
        session.spec,
        session.state,
        session.ctx,
        tool_names=session.tools,
        max_resolution=session.box.max_view_edge,
    )


def launch_prompt(
    folders: Sequence[str | Path],
    own: JobLayout,
    *,
    project: str = "",
    notes: Mapping[str, str] | None = None,
    instructions: str = "",
    atlas_loader: Any = None,
    library: str | Path | None = None,
) -> str:
    """The prompt that launches a registering agent on its brains, one or several: the role line,
    the statement, each brain's opening pages, notes, open review comments and status, the MCP
    tools, the paragraph on scripts and the person's *instructions*.

    *folders* are the brains' job folders; each goes by the name the MCP server gives it when
    opened in this order. *own* is the agent's own folder: its Python environment (made first when
    missing), scripts and scratch; for one brain its job folder. *notes* adds to each brain's
    notes, by its job folder's name. ``ImportError`` when the MCP package is missing; ``OSError`` or
    ``subprocess.SubprocessError`` when the environment cannot be made; ``ValueError`` for a
    folder without a job. *library* is the agent's own copy of the library, when it has one
    (:func:`langslice.job.library_copy.make_copy`): the prompt then says so and each brain's job
    folder names it. The environment's path is written again either way, so its Python imports
    the copy when *own* holds one.
    """
    from langslice.mcp.server import Brains, open_folder, opening_pages

    def no_job(path: str) -> Any:
        raise ValueError(f"No LangSlice job in {path}")

    for part in (Path(own.folder) / "scripts", Path(own.folder) / "scratch"):
        part.mkdir(parents=True, exist_ok=True)
    environment.ensure(own)
    environment.write_paths(own)
    write_library(own.folder)
    brains = Brains({})
    try:
        given_notes: dict[str, str] = {}
        for folder in folders:
            write_library(Path(folder))
            name = brains.add(open_folder(str(folder), no_job, atlas_loader))
            given_notes[name] = (notes or {}).get(Path(folder).name, "")
            if library is not None:
                library_copy.record_copy(folder, Path(library).parent)
        named = list(brains.held.items())
        first = named[0][1]
        several = len(named) > 1
        paragraph = scripting(several=several, library=library is not None).format(
            folder=own.folder,
            library=library,
            brain=first.job.folder,
            python=environment.python_of(environment.env_dir(own)),
            install=environment.install_command(own),
            machine=machine_words(),
            slots=gpu_slots(),
        )
        if several:
            listed = ", ".join(f"{name} ({start_folder(held)})" for name, held in named)
            role = BRAINS_ROLE.format(project=project, listed=listed)
        else:
            role = ONE_ROLE.format(name=named[0][0], folder=start_folder(first))
        lines = [role, "", statement([(name, statement_facts(held)) for name, held in named]), ""]
        for name, session in named:
            session.pages = session.pages or opening_pages(session)
            lines.append(opening_line(name, len(session.pages)))
            said = " ".join(part for part in (session.notes, given_notes[name]) if part.strip())
            if said:
                lines.append(BRAIN_NOTES.format(name=name, notes=said))
            lines += review_lines(name, session.job.layout, session.state)
            if not untouched(session.state):
                lines += [BRAIN_STATUS.format(name=name), status_and_notes(session.state), ""]
        served = ["start_job", "show_stack", *first.box.names]
        lines += [MCP_SERVED.format(served=f"{', '.join(served[:-1])} and {served[-1]}")]
        lines += ["", paragraph]
        if instructions.strip():
            lines += ["", PERSON_INSTRUCTIONS, instructions.strip()]
        return "\n".join(lines)
    finally:
        for session in brains.held.values():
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
