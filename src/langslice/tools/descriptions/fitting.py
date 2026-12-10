"""The fitting tools' descriptions: elastix and FireANTs SyN.

Each tool's description is data, read as
:mod:`~langslice.tools.descriptions.description` says.
"""

from __future__ import annotations

from typing import Literal

from langslice.core.fits.deformable.settings import DEFAULT_NEIGHBOURHOOD_UM
from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    Distance,
    Offered,
    PerCap,
    ToolDescription,
)
from langslice.tools.descriptions.landmarks import LANDMARK_MOVE_UM

FitMetric = Literal["mutual_information", "local_correlation"]
FitDetail = Literal["coarse", "standard", "fine"]

MASK_ARGUMENT = 'Mask name (ignores <0.5) or "none".'


def _elastix_body(on: ToolsOn) -> str:
    warp = on.say("fireants_syn", " or fit a warp")
    return (
        "Refines each section's current transform (from identity if unset) by intensity matching; "
        "does not search from scratch or mirror. Normalizes both images' 1st-99th percentiles "
        f"inside atlas outline to 0-1. Refuses deformed sections (undo first{warp}). Too-small "
        "restrict_to regions are skipped without writing. One undoable write."
    )


def _syn_body(on: ToolsOn) -> str:
    landmarks = on.say(
        "landmark_triangulation",
        " Displacements >${landmark_move} need landmarks first.",
    )
    return (
        "ANTs SyN (Avants et al. 2008) on GPU via FireANTs (Jena et al. 2026). Builds on each "
        "section's current registration (requires position and transform). Normalizes both "
        f"images' 1st-99th percentiles inside atlas outline to 0-1.{landmarks} One undoable write."
    )


ELASTIX_AFFINE = ToolDescription(
    summary="Fit sections' in-plane affine transforms with Elastix.",
    body=(_elastix_body,),
    arguments={
        "sections": Argument(
            list[str],
            REQUIRED,
            "${count} filenames.",
        ),
        "restrict_to": Argument(
            list[str],
            [],
            'Regions ("X:left"/"X:right" = one hemisphere '
            "of the animal) driving whole-section affine within "
            "${neighbourhood}; empty=all.",
        ),
        "section_image": Argument(
            str,
            "preprocessed",
            "Section image name.",
        ),
        "atlas_image": Argument(
            str,
            "nissl",
            "Atlas image name.",
        ),
        "mask": Argument(
            str,
            "none",
            MASK_ARGUMENT,
            requires="make_mask",
        ),
        "edges": Argument(
            bool,
            True,
            "Match gradient edges too.",
        ),
        "view": Argument(
            bool,
            True,
            "Return overlays.",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
    slots={
        "count": PerCap(capped="1-4", uncapped="1+"),
        "neighbourhood": Distance(DEFAULT_NEIGHBOURHOOD_UM, "{} um"),
    },
)

FIREANTS_SYN = ToolDescription(
    summary="Fit a diffeomorphic warp of the atlas onto sections with FireANTs SyN.",
    body=(_syn_body,),
    arguments={
        "sections": Argument(
            list[str],
            REQUIRED,
            "1-20 filenames.",
        ),
        "restrict_to": Argument(
            list[str],
            [],
            'Regions ("X:left"/"X:right" = one hemisphere '
            "of the animal) for local warp fading to 0 beyond "
            "neighbourhood; empty=all.",
        ),
        "section_image": Argument(
            str,
            "preprocessed",
            "Section image name.",
        ),
        "atlas_image": Argument(
            str,
            "nissl",
            "Atlas image name.",
        ),
        "mask": Argument(
            str,
            "none",
            MASK_ARGUMENT,
            requires="make_mask",
        ),
        "smoothness_um": Argument(
            float,
            80.0,
            "Update-field smoothing sigma in um (adult-mouse scale, auto-scaled to brain; "
            "total field uses 1/4). Larger bends less.",
        ),
        "metric": Argument(
            FitMetric,
            "mutual_information",
            "Similarity metric.",
        ),
        "edges": Argument(
            bool,
            True,
            "Match gradient edges too.",
        ),
        "detail": Argument(
            FitDetail,
            "standard",
            'Resolution/iteration level ("fine" = 10 um mouse-scale grid; finer is slower).',
        ),
        "view": Argument(
            bool,
            True,
            "Return overlays.",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
    slots={
        "landmark_move": Distance(LANDMARK_MOVE_UM, "~{} um"),
    },
)

DESCRIPTIONS: dict[str, ToolDescription] = {
    "elastix_affine": ELASTIX_AFFINE,
    "fireants_syn": FIREANTS_SYN,
}
