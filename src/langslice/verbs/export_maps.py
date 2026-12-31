"""The ``export_maps`` tool: the sections' maps written as files."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.exports.export import CIRCULAR_NOTE, export_stack, write_format
from langslice.job.run import Run, as_list


def export_maps(
    run: Run, sections: Sequence[str] = (), full_resolution: bool = False
) -> dict[str, Any]:
    """Write per-section atlas maps and stack exports from current state. Changes no
    registration.

    Writes sections/<name>/{coords.tif, labels.tif, labels_fiji.tif, labels.csv, residual.tif,
    maps.json, cells_ccf.csv} plus exports/{quicknii.json, visualign.json, layers/} and
    registration.json. Submit writes stack exports only; this writes per-section maps. Refused
    if all named sections are skipped.

    Args:
      sections: Filenames (empty=all).
      full_resolution: Write maps on original image pixels instead of working copy.

    Returns: The sections written and skipped, the files written and the time it took.
    """
    maps = write_format(
        "maps",
        run.job,
        run.workspace,
        sections=as_list(sections),
        full_resolution=bool(full_resolution),
    )
    if not (maps.sections or not maps.skipped):
        raise RefusedError(
            RefusalCode.PRECONDITION,
            "Nothing was exported: each skipped section's reason is under skipped; place the "
            "section first.",
            skipped=maps.skipped,
        )
    stack = export_stack(run.job, run.workspace)
    result: dict[str, Any] = {"status": "ok"}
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
