"""The landmark tools' descriptions: setting pairs and applying them.

Each tool's description is data, read as
:mod:`~langslice.tools.descriptions.description` says.
"""

from __future__ import annotations

from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.arguments import LandmarkPair
from langslice.tools.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    Offered,
    ToolDescription,
)

LANDMARK_MOVE_UM = 400.0


def _landmarks_body(on: ToolsOn) -> str:
    grid = on.say(
        "zoom",
        " On a zoom, use grid numbers (whole-picture px), naming zoom or whole picture.",
    )
    return (
        "Endpoints are x,y px from whole-picture top-left (including panel offsets; no "
        f"fractions/atlas coords).{grid} Warped overlay points map back to the section. Refuses "
        "gutter/out-of-image/off-atlas points (off-atlas refusal gives nearest valid point). "
        'Atlas-only pictures require look(mode="atlas", sections=[section]). Plane changes flag '
        "atlas endpoints stale. Equal endpoints on an overlay anchor tissue in place. Empty "
        "pairs+delete lists pairs without writing. One undoable write; run "
        "landmark_triangulation to apply."
    )


SET_LANDMARKS = ToolDescription(
    summary=(
        "Add, update, or delete corresponding landmark pairs for a section. "
        "Does not apply a warp."
    ),
    body=(_landmarks_body,),
    arguments={
        "section": Argument(
            str,
            REQUIRED,
            "Filename.",
        ),
        "pairs": Argument(
            list[LandmarkPair],
            [],
            "New: {atlas, section}. Update: add id + either/both endpoints (omitted stays). "
            "Max 4 with view=true.",
        ),
        "delete": Argument(
            list[str],
            [],
            'Pair IDs, or ["all"].',
        ),
        "view": Argument(
            bool,
            True,
            "Show atlas template / preprocessed crops per edited pair.",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
)

LANDMARK_TRIANGULATION = ToolDescription(
    summary="Apply a section's saved landmark pairs as a piecewise affine warp.",
    body=(
        "VisuAlign Delaunay mesh over section points + 4 fixed corners 10% outside image; "
        "composes onto current deformation (re-running replaces this landmark step). Needs >=3 "
        "pairs and linear placement; refuses repeated section points, zero-area triangles, and "
        "stale atlas planes. Place anchor pairs (equal endpoints) on aligned tissue to keep moves "
        "local. Folded triangles are applied and outlined in magenta. Editing pairs never warps "
        "until re-run. Undoable.",
    ),
    arguments={
        "section": Argument(
            str,
            REQUIRED,
            "Filename.",
        ),
        "view": Argument(
            bool,
            True,
            "Return overlay.",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
)

DESCRIPTIONS: dict[str, ToolDescription] = {
    "set_landmarks": SET_LANDMARKS,
    "landmark_triangulation": LANDMARK_TRIANGULATION,
}
