"""Writing a job's exports: the one call every door makes, and ``export_maps``.

:func:`export` writes one format of :data:`langslice.job.exports.formats.EXPORTERS`
(the window's Export menu, ``job.export`` in a script, ``submit``) from a
copy of the stack taken under the job lock
(:func:`langslice.job.exports.exporter.placed`), into the job's ``exports/``
folder. A ``sections`` option names sections by filename here, once.

``export_maps`` (a verb of the CLI and the library, not of the model-facing
doors) writes each placed section's maps (``sections/<name>/``) and then the
stack's files (:data:`~langslice.job.exports.formats.STACK_FORMATS`).
Nothing in the state changes. A job that persists nothing (a dry run)
writes nothing and reports what would be written.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.exports import public_files
from langslice.job.exports.exporter import Written, placed
from langslice.job.exports.formats import LISTED_IN_REGISTRATION, STACK_FORMATS, exporter
from langslice.tools.refusal import named_section, named_sections
from langslice.tools.run import Run, as_list

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionMaps
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


def _write(name: str, job: Job, workspace: Workspace, **options: Any) -> Written:
    """One format, written, without ``registration.json`` after it."""
    stack = placed(job, workspace)
    if "sections" in options:
        named = named_sections(stack.state, as_list(options["sections"]))
        options = {**options, "sections": tuple(record.id for record in named)}
    return exporter(name, **options).write(stack, job.layout.exports_dir)


def export(name: str, job: Job, workspace: Workspace, **options: Any) -> Written:
    """Write *job*'s registration in the format *name*, with the format's own
    *options* (``BAD_ARGUMENT`` for an unknown name or option, ``NOT_FOUND``
    for a section name that is no section's, and the format's refusals).
    A format ``registration.json`` lists
    (:data:`~langslice.job.exports.formats.LISTED_IN_REGISTRATION`) writes
    ``registration.json`` again, whose files are among the ones answered."""
    written = _write(name, job, workspace, **options)
    if name not in LISTED_IN_REGISTRATION:
        return written
    refreshed = _write("registration", job, workspace)
    return replace(written, files=[*written.files, *refreshed.files])


def export_stack(job: Job, workspace: Workspace) -> list[Written]:
    """Write the stack's files (:data:`STACK_FORMATS`), as ``submit`` does;
    a format with no placed section to write is left out."""
    written: list[Written] = []
    for name in STACK_FORMATS:
        try:
            written.append(_write(name, job, workspace))
        except RefusedError as refusal:
            if refusal.code != RefusalCode.PRECONDITION:
                raise
    return written


def section_maps(
    job: Job, workspace: Workspace, section: str, *, full_resolution: bool = False
) -> SectionMaps:
    """One section's maps in memory, from the stack as it stands
    (:func:`langslice.job.exports.public_files.section_maps`); ``NOT_FOUND``
    for a name that is no section's."""
    stack = placed(job, workspace)
    record = named_section(stack.state, section)
    return public_files.section_maps(stack, record, full_resolution=full_resolution)


CIRCULAR_NOTE = (
    "These sections' registrations were fitted on these channels' cell images, so the "
    "atlas borders were pulled onto those very cells: their regions in cells_ccf.csv "
    "(fitted_on true) are not independent counts. Count a channel no fit read, or "
    "refit without it."
)


def export_maps_tool(run: Run, sections: Sequence[str], full_resolution: bool) -> dict[str, Any]:
    """Run the ``export_maps`` verb: write the maps and the stack's files, answer.

    Parameters
    ----------
    run
        The run the tool is called in.
    sections, full_resolution
        The declared arguments as the model sent them
        (``tools/descriptions/bookkeeping.py``).

    Returns
    -------
    dict
        The reply: ``status`` (``error``, ``PRECONDITION``, when every
        section named was skipped), the sections written and skipped, the
        files written, and the time it took.
    """
    maps = _write(
        "maps",
        run.job,
        run.workspace,
        sections=as_list(sections),
        full_resolution=bool(full_resolution),
    )
    stack = export_stack(run.job, run.workspace)
    exported = bool(maps.sections or not maps.skipped)
    result: dict[str, Any] = {"status": "ok" if exported else "error"}
    if not exported:
        result["error"] = RefusalCode.PRECONDITION
        result["message"] = (
            "Nothing was exported: each skipped section's reason is under skipped; place the "
            "section first."
        )
    files = [*maps.files, *(file for written in stack for file in written.files)]
    result.update(
        written=maps.sections,
        skipped=maps.skipped,
        full_resolution=maps.facts["full_resolution"],
        files_written=maps.written,
        files=[{"path": path, "kind": kind} for path, kind in files],
        seconds=round(maps.seconds + sum(written.seconds for written in stack), 2),
    )
    if maps.facts["cells_skipped"]:
        result["cells_skipped"] = maps.facts["cells_skipped"]
    if maps.facts["circular"]:
        result["circular"] = maps.facts["circular"]
        result["circular_note"] = CIRCULAR_NOTE
    return result
