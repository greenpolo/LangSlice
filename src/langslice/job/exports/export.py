"""Writing a job's exports: the one call every door makes, and ``export_maps``."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.exports import public_files
from langslice.job.exports.exporter import Progress, Written, placed, quiet
from langslice.job.exports.formats import LISTED_IN_REGISTRATION, STACK_FORMATS, exporter
from langslice.job.refusal import named_section, named_sections
from langslice.job.run import as_list

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionMaps
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


def write_format(
    name: str, job: Job, workspace: Workspace, *, progress: Progress = quiet, **options: Any
) -> Written:
    """One format, written, without ``registration.json`` after it; *progress* hears of each
    section a format writes one by one."""
    stack = placed(job, workspace, progress)
    if "sections" in options:
        named = named_sections(stack.state, as_list(options["sections"]))
        options = {**options, "sections": tuple(record.id for record in named)}
    return exporter(name, **options).write(stack, job.layout.exports_dir)


def export(
    name: str, job: Job, workspace: Workspace, *, progress: Progress = quiet, **options: Any
) -> Written:
    """Write *job*'s registration in the format *name*, with the format's own *options*;
    *progress* is called ``(done, total)`` as a format that writes its sections one by one
    goes.

    ``BAD_ARGUMENT`` for an unknown name or option, ``NOT_FOUND`` for a section name that is
    no section's, and the format's refusals. A format ``registration.json`` lists
    (:data:`~langslice.job.exports.formats.LISTED_IN_REGISTRATION`) writes it again, whose
    files are among the ones answered.
    """
    written = write_format(name, job, workspace, progress=progress, **options)
    if name not in LISTED_IN_REGISTRATION:
        return written
    refreshed = write_format("registration", job, workspace)
    return replace(written, files=[*written.files, *refreshed.files])


def export_stack(job: Job, workspace: Workspace) -> list[Written]:
    """Write the stack's files (:data:`STACK_FORMATS`) as ``submit`` does, skipping empty ones."""
    written: list[Written] = []
    for name in STACK_FORMATS:
        try:
            written.append(write_format(name, job, workspace))
        except RefusedError as refusal:
            if refusal.code != RefusalCode.PRECONDITION:
                raise
    return written


def section_maps(
    job: Job, workspace: Workspace, section: str, *, full_resolution: bool = False
) -> SectionMaps:
    """One section's maps in memory, from the stack as it stands.

    ``NOT_FOUND`` for a name that is no section's.
    """
    stack = placed(job, workspace)
    record = named_section(stack.state, section)
    return public_files.section_maps(stack, record, full_resolution=full_resolution)


CIRCULAR_NOTE = (
    "These sections' registrations were fitted on these channels' cell images, so the "
    "atlas borders were pulled onto those very cells: their regions in cells_ccf.csv "
    "(fitted_on true) are not independent counts. Count a channel no fit read, or "
    "refit without it."
)
