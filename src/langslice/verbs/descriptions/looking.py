"""The looking tools' descriptions: pictures, the atlas, the status, files.

Each tool's description is data, read as
:mod:`~langslice.verbs.descriptions.description` says.
"""

from __future__ import annotations

from typing import Literal

from langslice.core.atlas.levels import OVERLAY_DEPTH
from langslice.core.sections import images
from langslice.core.sections.cells import DENSITY
from langslice.verbs.arguments import CuttingAngles
from langslice.verbs.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    Offered,
    PerCap,
    ToolDescription,
)

LookMode = Literal["section", "atlas", "overlay", "positioning", "planes"]
Warp = Literal["applied", "none"]


LOOK_REGISTRATIONS = (
    "{filename: num} previews earlier registrations on section/overlay without "
    "writing (a script's job.section(name).history lists them); omit sections "
    "to draw only these."
)


LOOK = ToolDescription(
    text=(
        "Draw pictures of sections and/or the atlas. Writes nothing."
        "\n\n"
        "Captions state positions, angles, scale, and section image; pictures are numbered for "
        "zoom and set_landmarks."
    ),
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
        "registrations": Argument(
            dict[str, int],
            {},
            LOOK_REGISTRATIONS,
        ),
        "sheet": Argument(
            bool,
            False,
            "Tile pictures into sheets of up to 16 (each still saved and numbered; zoom on a "
            "sheet zooms that tile's picture).",
            offered=Offered.UNCAPPED,
        ),
        "cutting_angles": Argument(
            CuttingAngles,
            {},
            'Preview tilt for "atlas" with positions_mm, or "planes" (omitted key keeps '
            "stack's or the section's).",
        ),
    },
    returns=PerCap(
        capped="Up to 4 pictures; extras in not_shown.",
        uncapped="All drawn pictures (with sheet, sheets plus tiled list).",
    ),
)

ZOOM = ToolDescription(
    text=(
        "Zoom into a pixel box or one atlas region of an earlier picture. Writes nothing."
        "\n\n"
        "Re-reads original file (working copy for positioning) at that picture's saved state "
        "(flagged stale if stack changed). Dashed green grid prints whole-picture px coordinates, "
        "valid in further zoom boxes and set_landmarks endpoints."
    ),
    arguments={
        "box": Argument(
            list[float],
            [],
            "[x0, y0, x1, y1] in pixels of the picture as shown (not micrometres), from its "
            "top-left; the grid numbers on a zoom are in the same pixels. "
            "Box or region, not both.",
        ),
        "picture": Argument(
            int,
            0,
            PerCap(
                capped="Picture number (0=newest non-zoom).",
                uncapped="Picture number (0=newest non-zoom). Box on a sheet zooms that tile's "
                "picture.",
            ),
        ),
        "region": Argument(
            str,
            "",
            'Atlas acronym/id (descendants included; "X:left"/"X:right" = one hemisphere '
            "of the animal, on either side of the picture as the placement turns it; "
            '"X:shown_left"/'
            '"X:shown_right" or "X:shown_top"/"X:shown_bottom" = that half as the section\'s '
            "picture shows it). "
            "Overlay only; draws only its border.",
        ),
        "resolution": PICTURE_SIZE,
    },
    returns="One picture; redrawn=false if cropped from saved image without extra detail.",
)


CELL_FIT_WORDS = (
    " An engine reads it by name: section_image of `langslice.engines.stalign`, "
    "`emlddmm` or `spomialign`, or one of extra_images of `stalign` or `emlddmm`, beside "
    "a stain. One image per channel keeps channels apart, each its own extra_images "
    "entry; one image of several weighted channels is one blended image."
)
"""How the engines take an image made from cells."""


MAKE_IMAGE = ToolDescription(
    text=(
        "Make, replace, or delete a named grayscale section image (from images or cell maps)."
        "\n\n"
        "Order: N4, CLAHE, weighted blend (mid-gray mean), contrast, gamma, invert; "
        "a fit reads the exact image look draws. With cells, rasterizes Gaussian cell density "
        "instead of section images."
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
            PerCap(
                capped="Return previews (up to 4 across stack).",
                uncapped="Return previews (all sections).",
            ),
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
)


STATUS = ToolDescription(
    text=(
        "Return stack state (sections, transforms, deformations, damage, images, "
        "angles, what the run asks you to change). Writes nothing."
        "\n\n"
        "A section's id is its filename, the same in status, look, zoom and submit. While "
        "nothing is placed, the reply says so in one line instead of listing every row."
    ),
)


MACHINE = ToolDescription(
    text=(
        "Return what the computer is doing now and over the last 15 minutes. Writes nothing."
        "\n\n"
        "Per minute: each GPU's use, memory and power, the processors, memory and page file, "
        "each drive's free space, and the processes using the most of them, each with the "
        "LangSlice job it works in (this_job: this job's). A monitor samples every 5 s in the "
        "background, so one call answers without a poll of your own."
    ),
)


REVIEW_COMMENTS = ToolDescription(
    text=(
        "Read human review comments left in the LangSlice window. Writes nothing."
        "\n\n"
        'Comments stay "open" until the section changes ("revised"). Returns overlays with '
        "yellow numbered boxes for open comments (plus box_px for zoom)."
    ),
)

DESCRIPTIONS: dict[str, ToolDescription] = {
    "look": LOOK,
    "zoom": ZOOM,
    "make_image": MAKE_IMAGE,
    "status": STATUS,
    "machine": MACHINE,
    "review_comments": REVIEW_COMMENTS,
}
