"""The landmark tools' descriptions: setting pairs and applying them.

Each tool's description is data, read as
:mod:`~langslice.verbs.descriptions.description` says.
"""

from __future__ import annotations

from langslice.verbs.arguments import LandmarkPair
from langslice.verbs.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    Offered,
    ToolDescription,
)

SET_LANDMARKS = ToolDescription(
    text=(
        "Add, update, or delete corresponding landmark pairs for a section. Does not apply a warp."
        "\n\n"
        "Rules: at most 4 pairs per call with view=true; landmark_triangulation needs at least 3 "
        "pairs in all; an atlas endpoint must lie inside the atlas outline (not on blank "
        "ground) and a section endpoint on the section's tissue, both read on the picture they "
        "are drawn on. The reply lists only the pairs this call changed, with a count of all."
        "\n\n"
        "Endpoints are x,y px from whole-picture top-left (including panel offsets; no "
        "fractions). On a zoom, use grid numbers (whole-picture px), naming zoom "
        "or whole picture. Or give coordinates instead of a picture: a section endpoint "
        '{"file_px": [x, y]} (image file pixels), an atlas endpoint {"atlas_um": [x, y, z]} '
        "(projected onto the section's plane; the reply gives off_plane_um). Warped overlay "
        "points map back to the section. Refuses "
        "gutter/out-of-image/off-atlas points (off-atlas refusal gives nearest valid point). "
        'Atlas-only pictures require look(mode="atlas", sections=[section]). Plane changes flag '
        "atlas endpoints stale. Equal endpoints on an overlay anchor tissue in place. Omit both "
        "pairs and delete to list current pairs without writing. One write; run "
        "landmark_triangulation to apply."
    ),
    arguments={
        "section": Argument(
            str,
            REQUIRED,
            "Filename.",
        ),
        "pairs": Argument(
            list[LandmarkPair],
            [],
            "New pairs omit id; updates include id and any changed endpoint. Max 4 with view=true.",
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
    text=(
        "Apply a section's saved landmark pairs as a piecewise affine warp."
        "\n\n"
        "VisuAlign Delaunay mesh over section points + 4 fixed corners 10% outside image; "
        "composes onto current deformation (re-running replaces this landmark step). Needs >=3 "
        "pairs and linear placement; refuses repeated section points, zero-area triangles, and "
        "stale atlas planes. Anchor aligned tissue with equal-endpoint pairs so moves stay "
        "local. Folded triangles are applied and outlined in magenta. Editing pairs never warps "
        "until re-run."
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
