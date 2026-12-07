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
from langslice.tools.arguments import CuttingAngles, PicturePoint
from langslice.tools.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    Offered,
    PerCap,
    ToolDescription,
)

LookMode = Literal["section", "atlas", "overlay", "positioning"]
Warp = Literal["applied", "none"]

CELL_FITS = ("stalign_lddmm", "emlddmm_stack", "spomialign")
CHANNEL_FITS = ("stalign_lddmm", "emlddmm_stack")


def _look_numbers(on: ToolsOn) -> str:
    users = on.listed(
        [
            ("zoom", "zoom"),
            ("grep_atlas", "grep_atlas"),
            ("set_landmarks", "set_landmarks"),
        ]
    )
    numbered = f"; pictures are numbered for {users}" if users else ""
    return f"Captions state positions, angles, scale, and section image{numbered}."


def _look_registrations(on: ToolsOn) -> str:
    lists = on.say("restore_registration", " (restore_registration lists them)")
    return (
        "{filename: num} previews earlier registrations on section/overlay without "
        f"writing{lists}; omit sections to draw only these."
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


def _grep_atlas_body(on: ToolsOn) -> str:
    zoom = on.say("zoom", ", zoom of overlay")
    return (
        "Text only. With points, returns region and ancestry per pixel "
        f"(requires an atlas-bearing picture: overlay{zoom}, or section-specific atlas; "
        "section-only refused)."
    )


def _grep_atlas_points(on: ToolsOn) -> str:
    grid = on.say("zoom", " (grid numbers on zoom)")
    return f"<=40 {{picture, x, y}} in whole-picture px from top-left{grid}."


def _status_summary(on: ToolsOn) -> str:
    masks = on.say("make_mask", ", masks")
    return (
        f"Return stack state (sections, transforms, deformations, damage, images{masks}, "
        "angles, running work, writable tasks). Writes nothing."
    )


def _read_file_body(on: ToolsOn) -> str:
    zoom = on.say("zoom", " (use zoom with its number)")
    return f"Image files return their views.jsonl index entry, never pixels{zoom}."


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
            "mm ruler, sections below).",
        ),
        "sections": Argument(
            list[str],
            [],
            "Filenames (extension optional; empty=all).",
        ),
        "positions_mm": Argument(
            list[float],
            [],
            'Atlas mm along slicing axis ("atlas"/"positioning").',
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
            requires="make_mask",
        ),
        "registrations": Argument(
            dict[str, int],
            {},
            _look_registrations,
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
            'Preview tilt for "atlas" with positions_mm only (omitted key keeps stack\'s).',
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


def cell_fit_words(on: ToolsOn) -> str:
    """How the fits take an image made from cells, for the tools the run has."""
    whole = on.listed([(name, name) for name in CELL_FITS], last="or")
    beside = on.listed([(name, name) for name in CHANNEL_FITS], last="or")
    if not whole:
        return ""
    words = f" A fit reads it by name: section_image of {whole}"
    if beside:
        words += (
            f", or one of extra_images of {beside}, beside a stain. One call per channel "
            "keeps channels apart, each its own extra_images entry; one call with several "
            "weighted channels makes one blended image"
        )
    return words + "."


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

GREP_ATLAS = ToolDescription(
    summary=(
        "Look up atlas regions by text/id or at pixel coordinates of saved pictures. "
        "Writes nothing."
    ),
    body=(_grep_atlas_body,),
    arguments={
        "query": Argument(
            str,
            "",
            "Substring on acronym/name, exact acronym, or id (empty if only points).",
        ),
        "section": Argument(
            str,
            "",
            "Optional filename; flags whether each match appears in its atlas plane.",
        ),
        "points": Argument(
            list[PicturePoint],
            [],
            _grep_atlas_points,
        ),
    },
    returns="<=40 matching rows and/or per-point regions.",
)

GREP_ATLAS_VIEW = ToolDescription(
    summary="Draw atlas planes with only the named regions' borders highlighted. Writes nothing.",
    arguments={
        "regions": Argument(
            list[str],
            REQUIRED,
            'Acronyms/names/ids (descendants included; "X:left"/"X:right" = one hemisphere '
            "of the animal).",
        ),
        "positions_mm": Argument(
            list[float],
            REQUIRED,
            "Atlas mm along slicing axis (clamped).",
        ),
        "cutting_angles": Argument(
            CuttingAngles,
            {},
            "Preview tilt (omitted key keeps stack's).",
        ),
        "resolution": PICTURE_SIZE,
    },
    returns="${pictures}, plus absent regions per position.",
    slots={
        "pictures": PerCap(
            capped="Up to 4 pictures",
            uncapped="One picture per position",
        ),
    },
)

STATUS = ToolDescription(
    summary=_status_summary,
)

LIST_FILES = ToolDescription(
    summary="List files and folders in the job folder. Writes nothing.",
    body=(
        "Key files: views.jsonl (picture index), state.json (stack/notes), job.json (settings).",
    ),
    arguments={
        "path": Argument(
            str,
            ".",
            'Relative folder ("."=job root).',
        ),
        "glob": Argument(
            str,
            "",
            'Glob filter below path (e.g. "*.json"); empty lists path directly.',
        ),
    },
    returns="<=200 entries (folders first).",
)

SEARCH_FILES = ToolDescription(
    summary="Search text files in the job folder. Writes nothing.",
    arguments={
        "query": Argument(
            str,
            REQUIRED,
            "Regex or plain text, case-insensitive.",
        ),
        "path": Argument(
            str,
            ".",
            "Relative folder or file.",
        ),
        "glob": Argument(
            str,
            "",
            "Filename/path glob filter.",
        ),
    },
    returns='<=60 "file:line: text" matches (skips binary/image files).',
)

READ_FILE = ToolDescription(
    summary="Read a text file in the job folder with line numbers. Writes nothing.",
    body=(_read_file_body,),
    arguments={
        "path": Argument(
            str,
            REQUIRED,
            "Relative file path.",
        ),
        "offset": Argument(
            int,
            0,
            "0-based starting line.",
        ),
        "limit": Argument(
            int,
            400,
            "Max lines (<=2000).",
        ),
    },
)

REVIEW_COMMENTS = ToolDescription(
    summary="Read human review comments left in the LangSlice window. Writes nothing.",
    body=(_review_body,),
)

DESCRIPTIONS: dict[str, ToolDescription] = {
    "look": LOOK,
    "zoom": ZOOM,
    "make_image": MAKE_IMAGE,
    "grep_atlas": GREP_ATLAS,
    "grep_atlas_view": GREP_ATLAS_VIEW,
    "status": STATUS,
    "list_files": LIST_FILES,
    "search_files": SEARCH_FILES,
    "read_file": READ_FILE,
    "review_comments": REVIEW_COMMENTS,
}
