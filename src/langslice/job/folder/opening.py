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

SETTINGS = frozenset(JobSpec.model_fields)


class NoJob(LookupError):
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
        image_folder=os.path.abspath(spec.image_folder),
        images=dict(spec.images),
        originals={name: scene for name, scene in originals.items() if scene is not None},
        job_folder=str(Path(job_folder)),
        emit=emit,
        atlas_loader=atlas_loader or load_atlas,
    )


def find(path: str | os.PathLike[str]) -> Path:
    """The job folder *path* names: itself when it holds ``job.json``, else ``<path>/langslice``;
    ``NoJob`` otherwise.
    """
    given = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    for folder in (given, job_folder_for(given)):
        if (folder / JOB_FILE).is_file() and holds_state(folder):
            return folder
    raise NoJob(
        f"No LangSlice job in {given} (neither a job folder nor an image folder "
        "with one beside it). Create the job first: `langslice.create_job(IMAGE_FOLDER)` or "
        "`langslice project`; a job made with job_dir elsewhere is named by its own folder."
    )


def read_spec(job_folder: Path) -> JobSpec:
    """The job's spec as its ``job.json`` holds it, opened as a resume, its image folder resolved
    from the job folder; ``NoJob``, with how to reattach the job, when the images are gone.
    A setting an older LangSlice wrote that this one no longer has is left out.
    """
    record = read_job_file(JobLayout(job_folder)) or {}
    data = {key: value for key, value in dict(record.get("spec") or {}).items() if key in SETTINGS}
    if not data:
        raise NoJob(f"{job_folder / 'job.json'} holds no job settings")
    images = held_image_folder(job_folder, record)
    if images is None or not images.is_dir():
        raise NoJob(
            f"The images of the job in {job_folder} are not in {images} any more. If they "
            "moved, reattach the job from their new folder: "
            f"langslice.create_job(NEW_IMAGE_FOLDER, job_dir={str(job_folder)!r}) with the "
            "settings of its job.json (or move the job folder back beside them, as "
            "<images>/langslice)."
        )
    data["image_folder"] = str(images)
    try:
        spec = JobSpec.from_dict(data)
    except ValueError as exc:
        raise ValueError(f"{job_folder / 'job.json'}: {exc}") from exc
    return spec.model_copy(update={"resume": True})
