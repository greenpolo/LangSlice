"""Opening a job folder: the one opener every door calls."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.core.workspace import Workspace
from langslice.job.folder.layout import (
    job_folder_for,
    locate_job_folder,
)
from langslice.job.folder.opening import context, find, read_spec
from langslice.job.job import Job
from langslice.job.settings.spec import JobSpec
from langslice.verbs.reference_card import write_card

if TYPE_CHECKING:
    from langslice.verbs.pipeline import ToolBox

logger = logging.getLogger(__name__)

OPEN_MAX_VIEW_EDGE = 1 << 15


@dataclass
class Opened:
    """One open job, as every door holds it: the job and its tools."""

    job: Job
    door: str = "library"
    _box: ToolBox | None = field(default=None, repr=False)

    @property
    def spec(self) -> JobSpec:
        return self.job.spec

    @property
    def ctx(self) -> Workspace:
        workspace = self.job.workspace
        assert workspace is not None
        return workspace

    @property
    def max_view_edge(self) -> int:
        """Largest picture a call may ask for: Claude's on the agent CLI, else
        :data:`OPEN_MAX_VIEW_EDGE`."""
        if self.door == "cli":
            from langslice.core.pictures.opening import CLAUDE_MAX_VIEW_EDGE

            return CLAUDE_MAX_VIEW_EDGE
        return OPEN_MAX_VIEW_EDGE

    def tools(self) -> ToolBox:
        """The verbs this job's spec has, as the tool door builds them, the
        pictures sized by the caller and the scripting verbs added. Calls are logged in
        ``logs/events.jsonl`` under the job's door (``cli``, ``mcp`` or ``library``).
        """
        if self._box is None:
            from langslice.core.pictures.sizes import AUTO_RESOLUTION
            from langslice.verbs.build import build_tools

            self._box = build_tools(
                self.job,
                max_view_edge=self.max_view_edge,
                level=AUTO_RESOLUTION,
                scripting=True,
                door=self.door,
            )
        return self._box

    def listed_verbs(self) -> list[str]:
        return list(self.tools().names)

    def close(self) -> None:
        self.job.close()


def _opened(job: Job, door: str) -> Opened:
    return Opened(job, door=door)


def open_folder(
    path: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
    persist: bool = True,
    door: str = "library",
) -> Opened:
    """Open the job *path* names (:func:`find`) as it stands on disk.

    *persist* False opens it read-only: nothing is written, the reference card included. *door*
    ``cli`` words the declarations for the CLI and caps its pictures at Claude's size.
    """
    folder = find(path)
    spec = read_spec(folder)
    ctx = context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    job = Job.load(spec, ctx, folder=folder, persist=persist)
    if persist:
        write_card(job.layout)
    return _opened(job, door)


def create(
    spec: JobSpec,
    *,
    folder: str | os.PathLike[str] | None = None,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
    door: str = "library",
) -> Opened:
    """A job for *spec*'s image folder, as every door makes one (``Job.open``, a resume when
    ``spec.resume``), with its reference card. *door* as in :func:`open_folder`.
    """
    if folder is None:
        folder = locate_job_folder(spec.image_folder, spec.job_dir, emit=emit or logger.info)
    ctx = context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    job = Job.open(spec, ctx, folder=folder)
    write_card(job.layout)
    return _opened(job, door)


def with_registration(
    spec: JobSpec,
    registration: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
) -> tuple[JobSpec, dict[str, Any]]:
    """*spec* with the linear registration in the file *registration* (QuickNII/VisuAlign
    JSON or XML, DeepSlice CSV/JSON/XML, a LangSlice ``registration.json``) as its supplied
    inputs, and the import report (sections placed, what did not match, refusals, ``warnings``,
    each also said through *emit*).

    The file's inputs replace those *spec* holds. ``ValueError`` when its entries cannot be
    matched one to one, or when no section could be placed.
    """
    from langslice.job.imports.placements import registration_inputs

    path = Path(os.path.abspath(os.path.expanduser(os.fspath(registration))))
    if not path.is_file():
        raise ValueError(f"No registration file at {path}")
    folder = Path(spec.job_dir) if spec.job_dir else job_folder_for(spec.image_folder)
    imported = registration_inputs(
        path, context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    )
    say = emit or logger.info
    for warning in imported.report["warnings"]:
        say(f"[registration] {warning}")
    supplied = {**spec.inputs, **imported.inputs}
    return spec.with_changes(inputs=supplied), imported.report
