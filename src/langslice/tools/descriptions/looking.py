"""The looking tools' descriptions: pictures, the atlas, the status, files.

Each tool's description is data, read as
:mod:`~langslice.tools.descriptions.description` says.
"""

from __future__ import annotations

from typing import Literal

from langslice.core.atlas.levels import OVERLAY_DEPTH
from langslice.core.sections import images
from langslice.core.sections.cells import DENSITY
from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.arguments import CuttingAngles
from langslice.tools.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    Offered,
    PerCap,
    ToolDescription,
)

LookMode = Literal["section", "atlas", "overlay", "positioning", "planes"]
Warp = Literal["applied", "none"]


def _look_numbers(on: ToolsOn) -> str:
    users = on.listed(
        [
            ("zoom", "zoom"),
            ("set_landmarks", "set_landmarks"),
        ]
    )
    numbered = f"; pictures are numbered for {users}" if users else ""
    return f"Captions state positions, angles, scale, and section image{numbered}."


LOOK_REGISTRATIONS = (
    "{filename: num} previews earlier registrations on section/overlay without "
    "writing (a script's job.section(name).history lists them); omit sections "
    "to draw only these."
)


def _look_sheet(on: ToolsOn) -> str:
    zoom = on.say("zoom", "; zoom on a sheet zooms that tile's picture")
    return f"Tile pictures into sheets of up to 16 (each still saved and numbered{zoom})."


def _zoom_body(on: ToolsOn) -> str:
    landmarks = on.say("set_landmarks", " and set_landmarks endpoints")
    return (
        "Re-reads original file (working copy for positioning) at that picture's saved state "
        "(flagged stale if stack changed). Dashed green grid prints whole-picture px coordinates, "
        f"valid in further zoom boxes{landmarks}."
    )


def _status_summary(on: ToolsOn) -> str:
    return (
        "Return stack state (sections, transforms, deformations, damage, images, masks, "
        "angles, running work, writable tasks). Writes nothing."
    )


def _review_body(on: ToolsOn) -> str:
    zoom = on.say("zoom", " for zoom")
    return (
        'Comments stay "open" until the section changes ("revised"). Returns overlays with '
        f"yellow numbered boxes for open comments (plus box_px{zoom})."
    )


LOOK = ToolDescription(
    summary="Draw pictures of sections and/or the atlas. Writes nothing.",
    body=(_look_numbers,),
    arguments={
        "mode": Argument(
            LookMode,
            REQUIRED,
            '"section" (oriented whole image), "atlas" (at positions_mm, or named sections\' '
            'planes), "overlay" (registered section + atlas_layers), "positioning" (atlas above '
            'mm ruler, sections below), "planes" (one section beside the atlas at each of '
            "positions_mm, all at one scale, to choose its depth and angles).",
        ),
        "sections": Argument(
            list[str],
            [],
            "Filenames (extension optional; empty=all).",
        ),
        "positions_mm": Argument(
            list[float],
            [],
            'Atlas mm along slicing axis ("atlas"/"positioning"/"planes", <=15 for planes).',
        ),
        "images": Argument(
            list[str],
            [],
            'Image name (gray), or <=6 raw channels (colour); empty="preprocessed".',
        ),
        "atlas_layers": Argument(
            list[str],
            [],
            'Atlas images and/or "borders"; empty="borders" (overlay) or "template" '
            "(atlas/positioning).",
        ),
        "atlas_opacity": Argument(
            float,
            0.5,
            '0-1 atlas opacity in "overlay".',
        ),
        "warp": Argument(
            Warp,
            "applied",
            '"applied" (with deformation) or "none" (linear only).',
        ),
        "resolution": PICTURE_SIZE,
        "layers": Argument(
            list[str],
            [],
            'Layer names (see status) or ["all"], on section/overlay.',
        ),
        "depth": Argument(
            int,
            OVERLAY_DEPTH,
            'Atlas ontology depth for "borders" (0=root; larger=finer).',
        ),
        "masks": Argument(
            list[str],
            [],
            "Mask names outlined at 0.5 on section/overlay.",
        ),
        "registrations": Argument(
            dict[str, int],
            {},
            LOOK_REGISTRATIONS,
        ),
        "sheet": Argument(
            bool,
            False,
            _look_sheet,
            offered=Offered.UNCAPPED,
        ),
        "cutting_angles": Argument(
            CuttingAngles,
            {},
            'Preview tilt for "atlas" with positions_mm, or "planes" (omitted key keeps '
            "stack's or the section's).",
        ),
    },
    returns="${pictures}",
    slots={
        "pictures": PerCap(
            capped="Up to 4 pictures; extras in not_shown.",
            uncapped="All drawn pictures (with sheet, sheets plus tiled list).",
        ),
    },
)

ZOOM = ToolDescription(
    summary="Zoom into a pixel box or one atlas region of an earlier picture. Writes nothing.",
    body=(_zoom_body,),
    arguments={
        "box": Argument(
            list[float],
            [],
            "[x0, y0, x1, y1] whole-picture px from top-left (grid numbers on a zoom). "
            "Box or region, not both.",
        ),
        "picture": Argument(
            int,
            0,
            "Picture number (0=newest non-zoom).${sheet_tiles}",
        ),
        "region": Argument(
            str,
            "",
            'Atlas acronym/id (descendants included; "X:left"/"X:right" = one hemisphere '
            "of the animal). "
            "Overlay only; draws only its border.",
        ),
        "resolution": PICTURE_SIZE,
    },
    returns="One picture; redrawn=false if cropped from saved image without extra detail.",
    slots={
        "sheet_tiles": PerCap(
            capped="",
            uncapped=" Box on a sheet zooms that tile's picture.",
        ),
    },
)


CELL_FIT_WORDS = (
    " An engine reads it by name: section_image of `langslice.engines.stalign`, "
    "`emlddmm` or `spomialign`, or one of extra_images of `stalign` or `emlddmm`, beside "
    "a stain. One image per channel keeps channels apart, each its own extra_images "
    "entry; one image of several weighted channels is one blended image."
)
"""How the engines take an image made from cells."""


MAKE_IMAGE = ToolDescription(
    summary="Make, replace, or delete a named grayscale section image (from images or cell maps).",
    body=(
        "Order: N4, CLAHE, weighted blend (mid-gray mean), contrast, gamma, invert; "
        "a fit reads the exact image look draws. With cells, rasterizes Gaussian cell density "
        "instead of section images. Undoable.",
    ),
    arguments={
        "name": Argument(
            str,
            REQUIRED,
            "Name (not a raw channel; replaces existing).",
        ),
        "sections": Argument(
            list[str],
            [],
            "Filenames (empty=all; can remake subset).",
        ),
        "weights": Argument(
            dict[str, float],
            {},
            "{image: weight}; empty=raw channels by tissue coverage.",
        ),
        "cells": Argument(
            dict[str, float],
            {},
            "{cell_channel: weight} instead of weights (no n4).",
        ),
        "cell_kernel_um": Argument(
            float,
            DENSITY.blur_um,
            "Cell Gaussian sigma in um (2-1000).",
        ),
        "clahe_clip": Argument(
            float | None,
            None,
            "0 (off) to 40; null=4 for images, 0 for cells.",
        ),
        "clahe_tiles": Argument(
            int,
            images.DEFAULT_CLAHE_TILES,
            "Tiles/side (1-32).",
        ),
        "n4": Argument(
            bool,
            False,
            "N4 illumination correction.",
        ),
        "contrast": Argument(
            list[float],
            [],
            "[low, high] fractions (0-1) stretched to full range.",
        ),
        "gamma": Argument(
            float,
            0.0,
            "0.1-10 (<1 brightens, >1 darkens; 0 or 1=linear).",
        ),
        "invert": Argument(
            bool,
            False,
            "Invert brightness.",
        ),
        "delete": Argument(
            bool,
            False,
            'Remove image (ignores other args; "preprocessed" refused).',
        ),
        "view": Argument(
            bool,
            True,
            "Return previews (${sections_shown}).",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
    slots={
        "sections_shown": PerCap(
            capped="up to 4 across stack",
            uncapped="all sections",
        ),
    },
)


STATUS = ToolDescription(
    summary=_status_summary,
)


MACHINE = ToolDescription(
    summary=(
        "Return what the computer is doing now and per minute of the last 15: each GPU's use, "
        "memory and power, the processors, memory and page file, each drive's free space, "
        "and the processes using the most of them, each with the LangSlice job it works in "
        "(this_job: this job's). A monitor samples every 5 s in the background, so one call "
        "answers without a poll of your own. Writes nothing."
    ),
)


REVIEW_COMMENTS = ToolDescription(
    summary="Read human review comments left in the LangSlice window. Writes nothing.",
    body=(_review_body,),
)

DESCRIPTIONS: dict[str, ToolDescription] = {
    "look": LOOK,
    "zoom": ZOOM,
    "make_image": MAKE_IMAGE,
    "status": STATUS,
    "machine": MACHINE,
    "review_comments": REVIEW_COMMENTS,
}
