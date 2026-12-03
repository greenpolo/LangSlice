"""The two STalign tools as the model sees them: descriptions and argument stubs."""

from __future__ import annotations

from typing import Any, Literal

from langslice.engines._blocks import NO_IMAGES, cell_image_words
from langslice.engines.stalign.settings import PUBLISHED_SORTING
from langslice.plugin_api import ToolsOn


def lddmm_description(on: ToolsOn) -> str:
    landmark_kept = on.say("set_landmarks", " (keeping landmark warps)")
    mask_from_sorting = on.say("make_mask", ' for make_mask source="fit"')
    cell_images = cell_image_words(on)
    return "\n".join(
        (
            "Fit the atlas onto sections with STalign, on their current registration.",
            "",
            "STalign (Clifton et al. 2023) LDDMM gradient descent with linear contrast matching "
            "and per-pixel tissue/background/artifact sorting, built for spatial transcriptomics "
            "and histology. Refines current registration (needs close start; slide=0, tissue=1; "
            "excludes marked damage; whole section only). Saves sorting with deformation"
            f"{mask_from_sorting}.",
            "",
            "Asynchronous: returns one work ID per section; running sections refuse writes until "
            "landing (one undo step each), arriving as notices on a later reply (status lists "
            "running work; submit waits).",
            "",
            "Args:",
            "  sections: 1-20 filenames.",
            "  section_image: Section image (gray).",
            f"  extra_images: Additional section images alongside section_image{cell_images}.",
            '  atlas_image: Atlas image ("nissl"->template fallback).',
            '  mask: "none" only (masks refused; sorts pixels itself).',
            "  kernel_um: Velocity smoothing kernel width in um (STalign's a, not displacement "
            "sigma); larger bends broader patches.",
            f'  fit: "warp" builds on existing deformation{landmark_kept}; "both" also refits '
            "transform (refused if holding a deformation).",
            "  displacement_um: Displacement penalty scale in um; larger permits bigger warps.",
            '  sorting: {"method": "classic"|"em"|"none"} + optional match_sd, background_sd, '
            "artifact_sd, background_mean, artifact_mean (slide=0, tissue=1), artifact (bool "
            'for "em"). "em" handles missing tissue; "none" uses all pixels.',
            "  iterations: Gradient steps.",
            "  view: Attach overlay/sorting pictures to notices.",
        )
    )


def stalign_lddmm(
    sections: list[str],
    section_image: str = "preprocessed",
    extra_images: list[str] = NO_IMAGES,
    atlas_image: str = "nissl",
    mask: str = "none",
    kernel_um: float = 500.0,
    fit: Literal["warp", "both"] = "warp",
    displacement_um: float = 94.0,
    sorting: dict[str, Any] = PUBLISHED_SORTING,
    iterations: int = 2000,
    view: bool = True,
) -> dict[str, Any]: ...


def plane_search_description(on: ToolsOn) -> str:
    del on
    return "\n".join(
        (
            "Estimate cutting angles and position per section with STalign's plane search. "
            "Writes nothing.",
            "",
            "Tests 27 trial planes per section (tilts -6/0/+6 deg, shifts -300/0/+300 um) from "
            "current placement, refines best, and reports pitch_deg, yaw_deg, position_mm, and "
            "at_search_edge (reaches ~6 deg from start). Excludes marked damage. Groups by yaw "
            "sign (mirrored sections reverse yaw sign, keeping pitch).",
            "",
            "Args:",
            "  sections: 1-8 filenames.",
            "  section_image: Section image name.",
            '  atlas_image: Atlas image ("nissl"->template fallback).',
            "  view: Return overlays at found planes (not written).",
        )
    )


def stalign_plane_search(
    sections: list[str],
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    view: bool = True,
) -> dict[str, Any]: ...
