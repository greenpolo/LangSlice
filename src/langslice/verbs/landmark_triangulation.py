"""The ``landmark_triangulation`` tool: the landmark warp applied, and its picture."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langslice.engines.landmarks import landmark_triangulation
from langslice.job.looking.look import requested_edge, show_result
from langslice.job.run import Run, pictured

if TYPE_CHECKING:
    pass


def landmark_triangulation_tool(
    run: Run, section: str, *, view: bool = True, resolution: int = 0
) -> dict[str, Any]:
    """Run the ``landmark_triangulation`` tool: apply, answer, picture.

    Parameters
    ----------
    run
        The run the tool is called in.
    section, view, resolution
        The declared arguments as the model sent them
        (``verbs/descriptions/landmarks.py``).

    Returns
    -------
    dict
        The reply (:meth:`LandmarksApplied.reply`), with a
        ``resolution_note`` when the edge was clamped, and its picture.
    """
    edge, note = requested_edge(run, resolution)
    applied = landmark_triangulation(run.job, run.workspace, section)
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
