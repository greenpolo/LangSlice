"""The ``export_maps`` tool: the sections' maps written as files."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from langslice.core.refusal import RefusedError
from langslice.job.exports.formats import export, write_stack
from langslice.job.exports.placed import MapsFacts
from langslice.job.run import Run, as_list


def export_maps(
    run: Run, sections: Sequence[str] = (), full_resolution: bool = False
) -> dict[str, Any]:
    """Write per-section atlas maps and stack exports from current state. Changes no
    registration.

    Writes sections/<name>/{coords.tif, labels.tif, labels_fiji.tif, labels.csv, residual.tif,
    cells_ccf.csv} plus exports/{quicknii.json, visualign.json} and registration.json. Submit
    writes stack exports only; this writes per-section maps. Refused if all named sections are
    skipped.

    Args:
      sections: Filenames (empty=all).
      full_resolution: Write maps on original image pixels instead of working copy.

    Returns: The sections written and skipped, the files written and the time it took.
    """
    maps = export(
        run.job,
        run.workspace,
        "maps",
        sections=as_list(sections),
        full_resolution=bool(full_resolution),
    )
    skipped = [asdict(item) for item in maps.skipped]
    if not maps.sections and maps.skipped:
        raise RefusedError(
            "Nothing was exported: each skipped section's reason is under skipped; place the "
            "section first.",
            skipped=skipped,
        )
    stack = write_stack(run.job, run.workspace)
    files = [*maps.files, *(path for written in stack for path in written.files)]
    result: dict[str, Any] = {
        "status": "ok",
        "written": maps.sections,
        "skipped": skipped,
        "full_resolution": bool(full_resolution),
        "files": [str(path) for path in files],
        "seconds": round(maps.seconds + sum(written.seconds for written in stack), 2),
    }
    if isinstance(maps.facts, MapsFacts) and maps.facts.cells_skipped:
        result["cells_skipped"] = [asdict(item) for item in maps.facts.cells_skipped]
    return result
