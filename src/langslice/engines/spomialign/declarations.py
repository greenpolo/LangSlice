"""The ``spomialign`` tool as the model sees it: its description and its argument stub."""

from __future__ import annotations

from typing import Any, Literal

from langslice.plugin_api import ToolsOn


def spomialign_description(on: ToolsOn) -> str:
    landmark_kept = on.say("set_landmarks", ", keeping landmark warps")
    return "\n".join(
        (
            "Register sections to the atlas with SPOmiAlign, on their current registration.",
            "",
            "SPOmiAlign (Wang et al. 2026) matches points across modalities with RoMa (DINOv2 "
            "dense matcher), without intensity comparison or iteration (seconds/call). Refines "
            "current placement (no scratch search); reads section as 8-bit RGB against "
            "dark-on-white brightfield Nissl. Excludes marked damage and masks (<0.5) by "
            "dropping matches there (estimates no mask). One undoable write.",
            "",
            "Args:",
            "  sections: 1-20 filenames.",
            '  fit: "transform" (affine, or rigid), "warp" (smoothed match warp on current '
            f'registration{landmark_kept}), or "both" (affine then warp). "transform"/"both" '
            "refused if holding a deformation.",
            '  rigid: Rotation+shift only (fit="transform" only).',
            "  section_image: Section image name.",
            '  atlas_image: Atlas image ("nissl"->template fallback).',
            '  mask: Mask name (drops matches <0.5) or "none".',
            "  smoothness_um: Gaussian sigma in atlas um smoothing warp displacement; larger "
            "bends broader regions.",
            "  matches: Top matched pairs used.",
            "  view: Return overlays.",
        )
    )


def spomialign(
    sections: list[str],
    fit: Literal["transform", "warp", "both"],
    rigid: bool = False,
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    mask: str = "none",
    smoothness_um: float = 150.0,
    matches: int = 5000,
    view: bool = True,
) -> dict[str, Any]: ...
