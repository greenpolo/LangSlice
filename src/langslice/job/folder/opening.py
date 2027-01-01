"""Reading a job folder from disk: finding it, its settings and the workspace of its images."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from langslice.core.atlas.atlas import load_atlas
from langslice.core.workspace import Workspace
from langslice.job.converting import original_scene
from langslice.job.folder.layout import (
    JOB_FILE,
    JobLayout,
    held_image_folder,
    job_folder_for,
    read_job_file,
)
from langslice.job.settings.spec import JobSpec
from langslice.job.stack_files import holds_state

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas


class NoJobError(LookupError):
    """The folder holds no job (and is no image folder with one beside it)."""


def context(
    spec: JobSpec,
    job_folder: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    emit: Callable[[str], None] | None = None,
) -> Workspace:
    """The workspace of *spec*'s images with its job folder *job_folder*."""
    originals = {name: original_scene(path) for name, path in spec.images.items()}
    return Workspace(
        settings=spec.image_settings(),
        image_folder=os.path.normpath(Path(spec.image_folder).absolute()),
        images=dict(spec.images),
        originals={name: scene for name, scene in originals.items() if scene is not None},
        job_folder=str(Path(job_folder)),
        emit=emit,
        atlas_loader=atlas_loader or load_atlas,
    )


def find(path: str | os.PathLike[str]) -> Path:
    """The job folder *path* names (itself, or ``<path>/langslice``); ``NoJobError`` otherwise."""
    given = Path(os.path.normpath(Path(path).expanduser().absolute()))
    for folder in (given, job_folder_for(given)):
        if (folder / JOB_FILE).is_file() and holds_state(folder):
            return folder
    raise NoJobError(
        f"No LangSlice job in {given} (neither a job folder nor an image folder "
        "with one beside it). Create the job first: `langslice.create_job(IMAGE_FOLDER)` or "
        "`langslice project`; a job made with job_dir elsewhere is named by its own folder."
    )


def read_spec(job_folder: Path) -> JobSpec:
    """The job's spec from its ``job.json``, as a resume, settings this LangSlice no longer has
    left out; ``NoJobError``, saying how to reattach the job, when its images are gone."""
    record = read_job_file(JobLayout(job_folder)) or {}
    data = {k: v for k, v in dict(record.get("spec") or {}).items() if k in JobSpec.model_fields}
    if not data:
        raise NoJobError(f"{job_folder / 'job.json'} holds no job settings")
    images = held_image_folder(job_folder, record)
    if images is None or not images.is_dir():
        raise NoJobError(
            f"The images of the job in {job_folder} are not in {images} any more. If they "
            "moved, reattach the job from their new folder: "
            f"langslice.create_job(NEW_IMAGE_FOLDER, job_dir={str(job_folder)!r}) with the "
            "settings of its job.json (or move the job folder back beside them, as "
            "<images>/langslice)."
        )
    try:
        spec = JobSpec.from_dict({**data, "image_folder": str(images)})
    except ValueError as exc:
        raise ValueError(f"{job_folder / 'job.json'}: {exc}") from exc
    return spec.model_copy(update={"resume": True})
