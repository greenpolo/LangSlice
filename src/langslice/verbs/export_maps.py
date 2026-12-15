"""The ``export_maps`` tool: the sections' maps written as files."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from langslice.core.refusal import RefusalCode
from langslice.job.exports.export import CIRCULAR_NOTE, export_stack, write_format
from langslice.job.run import Run, as_list

if TYPE_CHECKING:
    pass


def export_maps_tool(run: Run, sections: Sequence[str], full_resolution: bool) -> dict[str, Any]:
    """Run the ``export_maps`` verb: write the maps and the stack's files, answer.

    Parameters
    ----------
    run
        The run the tool is called in.
    sections, full_resolution
        The declared arguments as the model sent them
        (``verbs/descriptions/bookkeeping.py``).

    Returns
    -------
    dict
        The reply: ``status`` (``error``, ``PRECONDITION``, when every
        section named was skipped), the sections written and skipped, the
        files written, and the time it took.
    """
    maps = write_format(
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
