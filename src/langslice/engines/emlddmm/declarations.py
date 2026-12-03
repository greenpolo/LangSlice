"""The two emlddmm tools as the model sees them: descriptions and argument stubs."""

from __future__ import annotations

from typing import Any, Literal

from langslice.engines._blocks import NO_IMAGES, cell_image_words
from langslice.engines.emlddmm.settings import PUBLISHED_SORTING
from langslice.plugin_api import ToolsOn


def stack_description(on: ToolsOn) -> str:
    landmark_kept = on.say("set_landmarks", " (keeping landmark warps)")
    mask_from_sorting = on.say("make_mask", ' for make_mask source="fit"')
    cell_images = cell_image_words(on)
    return "\n".join(
        (
            "Jointly fit a whole placed stack to one 3-D deformed atlas with emlddmm, "
            "on its current plane.",
            "",
            "emlddmm (Tward et al. 2025) jointly fits one 3-D atlas warp, shared stack "
            "scale/shear, and per-section rigid motion, with block contrast matching and EM "
            "tissue/background/artifact sorting; built for dense, evenly spaced series. Keeps "
            "positions/angles fixed. No centring step: atlas outline must already overlap "
            f"tissue. Refines current registration{landmark_kept}; excludes marked damage; "
            f"saves EM sorting{mask_from_sorting}.",
            "",
            "Deformed or transform-frozen sections keep their transform (rigid motion folded "
            "into deformation); unwritable sections still constrain the stack. Asynchronous: "
            "returns work ID; running sections refuse writes until landing (one undo step, <=4 "
            "overlays in notice).",
            "",
            "Args:",
            "  sections: 2+ filenames (empty=all with position and transform).",
            "  slot_um: Required slicing-axis grid spacing in um (e.g. thickness or ~half "
            "interval); sections snap <=0.5 slot, no shared slots; refused if over memory "
            "(suggests spacing).",
            "  section_image: Section image (0-1 gray).",
            f"  extra_images: Additional section images alongside section_image{cell_images} "
            "(scaled 0-1).",
            '  atlas_image: Atlas image ("nissl"->template fallback).',
            '  mask: Shared mask name (soft pixel weights) or "none".',
            "  kernel_um: 3-D velocity smoothing kernel width in um (emlddmm's a, across "
            "sections too).",
            '  fit: "transform" (rigid + shared scale/shear), "warp" (3-D warp only), or "both".',
            "  warp_freedom: Warp flexibility (larger bends more).",
            "  iterations: Steps at 200 um scale (100 and 50 um use 1/2 and 1/4).",
            "  sorting: Optional EM starts (0-1): match_sd, background_sd, artifact_sd, "
            'background_mean, artifact_mean (no "method"/"artifact").',
            "  view: Attach <=4 overlays to notice.",
        )
    )


def emlddmm_stack(
    sections: list[str],
    slot_um: float,
    section_image: str = "preprocessed",
    extra_images: list[str] = NO_IMAGES,
    atlas_image: str = "nissl",
    mask: str = "none",
    kernel_um: float = 500.0,
    fit: Literal["transform", "warp", "both"] = "both",
    warp_freedom: float = 10000.0,
    iterations: int = 100,
    sorting: dict[str, Any] = PUBLISHED_SORTING,
    view: bool = True,
) -> dict[str, Any]: ...


def plane_description(on: ToolsOn) -> str:
    del on
    return "\n".join(
        (
            "Estimate stack cutting angles and spacing with emlddmm's 3-D affine fit. "
            "Writes nothing.",
            "",
            "Fits one 3-D affine (free plane, no warp) to the placed stack: one pitch/yaw and "
            "global spacing scale/shift. No centring step (atlas outline must overlap tissue) "
            "and cannot flip mirrored sections (they show high residual turn/shift). Refuses "
            "shared slots or stacks over memory.",
            "",
            "Args:",
            "  sections: 2+ filenames (empty=all placed).",
            "  slot_um: Required slicing-axis grid spacing in um (e.g. thickness or ~half "
            "interval).",
            "  section_image: Section image (0-1 gray).",
            '  atlas_image: Atlas image ("nissl"->template fallback).',
            "  iterations: Steps at 200 um scale (100 and 50 um use 1/2 and 1/4).",
            "  view: Return <=4 overlays at found plane (not written).",
        )
    )


def emlddmm_plane(
    sections: list[str],
    slot_um: float,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    iterations: int = 100,
    view: bool = True,
) -> dict[str, Any]: ...
