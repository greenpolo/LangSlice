"""Opening a job folder: the one opener every door calls.

:func:`open_folder` reads an existing job as it stands (``Job.load``: nothing
rewritten, so a call beside a running agent changes nothing until its first
write; *persist* False writes nothing at all, for the window and the
exporters) and :func:`create` makes or resumes one from its settings through
the same ingest every door uses (``Job.open``). Both write the job folder's
reference card (:mod:`langslice.toolbox.reference_card`) and return an
:class:`Opened`, whose tools (:meth:`Opened.tools`) are the same toolbox
every door builds. The agent CLI, the library, MCP, LangSlice's own agent and
the window open jobs here.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.core.workspace import Workspace
from langslice.job.folder.layout import (
    JobLayout,
    held_image_folder,
    job_folder_for,
    locate_job_folder,
    read_job_file,
)
from langslice.job.job import Job
from langslice.job.settings.spec import JobSpec
from langslice.toolbox.reference_card import write_card

if TYPE_CHECKING:
    from langslice.tools.pipeline import ToolBox

logger = logging.getLogger(__name__)

OPEN_MAX_VIEW_EDGE = 1 << 15

VIEWER_KEY = "viewer"


def job_viewer(layout: JobLayout) -> str:
    """The job's viewer for the agent CLI's pictures (``job.json``
    ``viewer``, written by ``langslice job FOLDER init --viewer``), else
    :data:`langslice.core.pictures.opening.DEFAULT_VIEWER`."""
    from langslice.core.pictures.opening import DEFAULT_VIEWER, VIEWER_LIMITS

    try:
        held = (read_job_file(layout) or {}).get(VIEWER_KEY)
    except (OSError, ValueError):
        held = None
    return held if held in VIEWER_LIMITS else DEFAULT_VIEWER


class NoJob(LookupError):
    """The folder holds no job (and is no image folder with one beside it)."""


def context(
    spec: JobSpec,
    job_folder: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
) -> Workspace:
    """The workspace of *spec*'s images with its job folder *job_folder*."""
    kwargs: dict[str, Any] = {}
    if atlas_loader is not None:
        kwargs["atlas_loader"] = atlas_loader
    return Workspace(
        settings=spec.image_settings(),
        image_folder=os.path.abspath(spec.image_folder),
        images=dict(spec.images),
        job_folder=str(Path(job_folder)),
        emit=emit,
        **kwargs,
    )


def find(path: str | os.PathLike[str]) -> Path:
    """The job folder *path* names: *path* itself when it holds ``job.json``,
    else the job folder beside the images (``<path>/langslice``). ``NoJob``
    otherwise."""
    given = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    for folder in (given, job_folder_for(given)):
        if (folder / "job.json").is_file() and (folder / "state.json").is_file():
            return folder
    raise NoJob(
        f"No LangSlice job in {given} (neither a job folder nor an image folder "
        "with one beside it). Create the job first: `langslice job IMAGE_FOLDER init`; a job "
        "made with init --job-dir is named by its own folder."
    )


def read_spec(job_folder: Path) -> JobSpec:
    """The job's spec as its ``job.json`` holds it, opened as a resume.

    The image folder is resolved from the job folder
    (:func:`~langslice.job.folder.layout.held_image_folder`: the default job
    folder's
    images are its parent, wherever it moved). ``NoJob``, with how to
    reattach the job, when its images are not where it says."""
    record = read_job_file(JobLayout(job_folder)) or {}
    data = dict(record.get("spec") or {})
    if not data:
        raise NoJob(f"{job_folder / 'job.json'} holds no job settings")
    images = held_image_folder(job_folder, record)
    if images is None or not images.is_dir():
        raise NoJob(
            f"The images of the job in {job_folder} are not in {images} any more. If they "
            "moved, reattach the job from their new folder: langslice job NEW_IMAGE_FOLDER "
            f"init --job-dir {job_folder} (or move the job folder back beside them, as "
            "<images>/langslice)."
        )
    data["image_folder"] = str(images)
    try:
        spec = JobSpec.from_dict(data)
    except ValueError as exc:
        raise ValueError(f"{job_folder / 'job.json'}: {exc}") from exc
    return spec.model_copy(update={"resume": True})


@dataclass
class Opened:
    """One open job, as every door holds it: the job and its tools."""

    job: Job
    door: str = "agent"
    viewer: str | None = None
    _box: ToolBox | None = field(default=None, repr=False)

    @property
    def spec(self) -> JobSpec:
        return self.job.spec

    @property
    def ctx(self) -> Workspace:
        """The workspace the job's sections and atlas are read through."""
        workspace = self.job.workspace
        assert workspace is not None
        return workspace

    @property
    def max_view_edge(self) -> int:
        """The largest picture a call may ask for: the viewer's, or
        :data:`OPEN_MAX_VIEW_EDGE` for a script."""
        if self.viewer is None:
            return OPEN_MAX_VIEW_EDGE
        from langslice.core.pictures.opening import VIEWER_LIMITS

        return VIEWER_LIMITS[self.viewer][1]

    def tools(self) -> ToolBox:
        """The verbs this job's spec has, as the tool door builds them (one
        toolbox per open job), with the gates off, the pictures sized by
        the caller (``view.resolution`` up to :attr:`max_view_edge`) and
        the scripting verbs (``export_maps``) added. Its
        calls are logged in ``logs/events.jsonl`` as door ``cli``, or
        ``library`` for a script (door ``agent``)."""
        if self._box is None:
            from langslice.core.pictures.sizes import AUTO_RESOLUTION
            from langslice.toolbox.build import build_tools

            self._box = build_tools(
                self.job,
                max_view_edge=self.max_view_edge,
                level=AUTO_RESOLUTION,
                scripting=True,
                door=self.door,
                event_door="library" if self.door == "agent" else self.door,
            )
        return self._box

    def listed_verbs(self) -> list[str]:
        """The job's verbs, in registry order."""
        return list(self.tools().names)

    def close(self) -> None:
        """Finish the job's background writes (the pictures)."""
        self.job.close()


def _opened(job: Job, door: str) -> Opened:
    return Opened(job, door=door, viewer=job_viewer(job.layout) if door == "cli" else None)


def open_folder(
    path: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
    persist: bool = True,
    door: str = "agent",
) -> Opened:
    """Open the job *path* names (:func:`find`) as it stands on disk.

    *persist* False opens it read-only: nothing is written, the reference card
    included. *door* ``cli`` opens it for the agent CLI: its declarations
    worded for the CLI, its pictures capped at the job's viewer's
    (:func:`job_viewer`).
    """
    folder = find(path)
    spec = read_spec(folder)
    ctx = context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    job = Job.load(
        spec, ctx, folder=folder, results_path=_results_path(spec, folder), persist=persist
    )
    if persist:
        write_card(job.layout)
    return _opened(job, door)


def create(
    spec: JobSpec,
    *,
    folder: str | os.PathLike[str] | None = None,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
    door: str = "agent",
) -> Opened:
    """A job for *spec*'s image folder, as every door makes one
    (``Job.open``: the job folder *folder*, else beside the images or
    ``spec.job_dir``; ingest, host inputs, first checkpoint; a resume when
    ``spec.resume``), with its reference card. *door* as in
    :func:`open_folder`."""
    if folder is None:
        folder = locate_job_folder(spec.image_folder, spec.job_dir, emit=emit or logger.info)
    ctx = context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    job = Job.open(spec, ctx, folder=folder, results_path=_results_path(spec, folder))
    write_card(job.layout)
    return _opened(job, door)


def _results_path(spec: JobSpec, folder: str | os.PathLike[str]) -> str:
    return spec.out or str(JobLayout(Path(folder)).results_file)


REGISTRATION_EXCLUDES = ("positions", "transforms", "angles", "orientation")


def with_registration(
    spec: JobSpec,
    registration: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
) -> tuple[JobSpec, dict[str, Any]]:
    """*spec* with the linear registration in the file *registration* (made
    elsewhere: QuickNII/VisuAlign JSON or XML, DeepSlice CSV/JSON/XML, a
    LangSlice ``registration.json``) as its supplied inputs, and the import
    report (``job.imports.placements.registration_inputs``: sections placed,
    what did
    not match, refusals, ``warnings``, each also said through *emit*).

    ``ValueError`` when *spec* already supplies positions, transforms,
    angles or an orientation (the registration supplies them), when its
    entries cannot be matched one to one, or when no section could be
    placed.
    """
    from langslice.job.imports.placements import registration_inputs

    clashes = [key for key in REGISTRATION_EXCLUDES if spec.inputs.get(key)]
    if clashes:
        raise ValueError(
            f"A registration file supplies the {', '.join(clashes)}; give "
            "either the file or those inputs, not both"
        )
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
