"""The ``landmark_triangulation`` tool: the landmark warp applied, and its picture."""

from __future__ import annotations

from typing import Any

from langslice.engines.landmarks import landmark_triangulation as triangulated
from langslice.job.looking.look import requested_edge, show_result
from langslice.job.run import Run, pictured


def landmark_triangulation(
    run: Run, section: str, view: bool = True, resolution: int = 0
) -> dict[str, Any]:
    """Apply a section's saved landmark pairs as a piecewise affine warp.

    VisuAlign Delaunay mesh over section points + 4 fixed corners 10% outside image; composes
    onto current deformation (re-running replaces this landmark step). Needs >=3 pairs and
    linear placement; refuses repeated section points, zero-area triangles, and stale atlas
    planes. Anchor aligned tissue with equal-endpoint pairs so moves stay local. Folded
    triangles are applied and outlined in magenta. Editing pairs never warps until re-run.

    Args:
      section: Filename.
      view: Return overlay.
      resolution: Long edge px (0=default).
    """
    edge, note = requested_edge(run, resolution)
    applied = triangulated(run.job, run.workspace, section)
    result = applied.reply()
    if note:
        result["resolution_note"] = note
    if not run.shows(view):
        return result
    shown = show_result(
        run.job,
        run.workspace,
        "landmark_triangulation",
        "overlay",
        [applied.section],
        resolution=edge,
    )
    return pictured(result, shown)
