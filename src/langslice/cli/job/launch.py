"""The launch prompt of a registering agent, with the agent's environment made."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from langslice.cli.job import environment
from langslice.job import library_copy
from langslice.job.folder.layout import JobLayout
from langslice.job.folder.opening import find
from langslice.mcp.server import Brains, open_folder
from langslice.runtime.machine import first_gpu, machine_words
from langslice.runtime.slots import gpu_slots
from langslice.verbs.events import MCP_TOOLS
from langslice.verbs.handle import JobHandle
from langslice.verbs.prompt import Brain, folder_slots, gpu_share, launch_text, scripting
from langslice.verbs.reference_card import write_engine_notes

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

ROLE = "register"
NUMBERED = re.compile(r"^(\d{6})_")


def start_folder(handle: JobHandle) -> str:
    """The folder a brain's ``start_job`` names: its image folder, or its job folder when the job
    sits elsewhere (``--job-dir``) or the image folder finds another job."""
    images = str(handle.workspace.image_folder)
    try:
        if Path(find(images)) == Path(handle.job.folder):
            return images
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

    *own* is the agent's own folder: its Python environment (made when missing), scripts and
    scratch. *notes* add to each brain's notes, by its job folder's name. *library* is the
    agent's own copy of the library, which the prompt names and each brain's job records.
    ``NoJobError`` for a folder without a job; ``OSError`` or ``SubprocessError`` when the
    environment cannot be made."""
    for part in ("scripts", "scratch"):
        (Path(own.folder) / part).mkdir(parents=True, exist_ok=True)
    environment.ensure(own)
    environment.write_paths(own)
    brains = Brains({})
    for folder in folders:
        write_engine_notes(Path(folder))
        brains.add(open_folder(str(folder), atlas_loader))
        if library is not None:
            library_copy.record_copy(folder, Path(library).parent)
    held = [
        Brain(
            name, start_folder(session.handle), session.handle, (notes or {}).get(Path(f).name, "")
        )
        for (name, session), f in zip(brains.held.items(), folders, strict=True)
    ]
    scripts = scripting(several=len(held) > 1, library=library is not None).format(
        **folder_slots(own.folder, held[0].handle.job.folder),
        library=library,
        python=environment.python_of(environment.env_dir(own)),
        machine=machine_words(),
        slots=gpu_share(gpu_slots(), gpu=first_gpu()[0] is not None),
    )
    return launch_text(
        held, served=MCP_TOOLS, scripts=scripts, project=project, instructions=instructions
    )


def save(layout: JobLayout, role: str, text: str) -> Path:
    """Save *text* exactly in ``logs/launches/<next six-digit number>_<role>.md``."""
    folder = layout.launches_dir
    folder.mkdir(parents=True, exist_ok=True)
    taken = [int(m.group(1)) for path in folder.iterdir() if (m := NUMBERED.match(path.name))]
    number = max(taken, default=0) + 1
    while True:
        try:
            with (folder / f"{number:06d}_{role}.md").open(
                "x", encoding="utf-8", newline="\n"
            ) as out:
                out.write(text)
        except FileExistsError:
            number += 1
            continue
        return folder / f"{number:06d}_{role}.md"
