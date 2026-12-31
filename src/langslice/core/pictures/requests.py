"""What one picture is asked to show: a request tagged by its ``kind``, and the picture sizes.

A picture's recipe saves its request as ``args``; ``args.zoom`` is the window it shows,
``[x0, y0, x1, y1]`` fractions of the unzoomed picture's content.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

from annotated_types import Ge, Le, Len
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from langslice.core.atlas.images import atlas_images
from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.atlas.regions import RegionSet
from langslice.core.pictures.lines import AUTO_BORDER_COLOR
from langslice.core.refusal import RefusedError
from langslice.core.sections import images as images_
from langslice.core.sections.channels import channel_colors, colour_page
from langslice.core.sections.images import (
    PREPROCESSED,
    Channels,
    FileColours,
    OneImage,
    SectionLook,
)
from langslice.core.stack.section import SectionRecord
from langslice.core.workspace import Workspace

DEFAULT_EDGE_PX = 1024
OPENING_EDGE_PX = 512
MIN_RESOLUTION = 128
MAX_IMAGES_PER_CALL = 4
MAX_PLANES = 15
MAX_OVERLAY_CHANNELS = 6
MIN_ZOOM_PX = 2.0
"""The least width and height, in pixels of the unzoomed picture, a zoom box covers."""
DEFAULT_BORDER_THICKNESS = 1.0
BORDERS = "borders"

Angles = tuple[float, float]
Edge = Annotated[int, Ge(1)] | None
"""A picture's long edge in pixels; None: :data:`DEFAULT_EDGE_PX`."""
Fraction = Annotated[float, Ge(0.0), Le(1.0)]
BorderColor = Literal["auto", "black", "white"]
Deformation = Literal["applied", "none"]


def _ordered(window: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if window[2] <= window[0] or window[3] <= window[1]:
        raise ValueError("a zoom window is [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
    return window


Window = Annotated[tuple[Fraction, Fraction, Fraction, Fraction], AfterValidator(_ordered)]
FROZEN = ConfigDict(frozen=True, extra="forbid")


class AtlasRequest(BaseModel):
    """The atlas plane at *position_mm*: at *section*'s own plane (its landmarks marked), else
    at *cutting_angles* (None: the stack's)."""

    model_config = FROZEN
    kind: Literal["atlas"] = "atlas"
    position_mm: float
    section: str | None = None
    cutting_angles: Angles | None = None
    atlas_layers: tuple[str, ...] = ("template",)
    depth: Annotated[int, Ge(0)] = OVERLAY_DEPTH
    border_color: BorderColor = AUTO_BORDER_COLOR
    border_thickness: float = DEFAULT_BORDER_THICKNESS
    long_edge: Edge = None
    zoom: Window | None = None


class SectionRequest(BaseModel):
    """One section as corrected, alone: *images* (none: ``preprocessed``)."""

    model_config = FROZEN
    kind: Literal["section"] = "section"
    section: str
    images: tuple[str, ...] = ()
    long_edge: Edge = None
    zoom: Window | None = None


class OverlayRequest(BaseModel):
    """One section under its registration with *atlas_layers* on it (``borders`` the region
    lines), the atlas images at *atlas_opacity*, the *highlight* regions thick (with
    *highlight_only*, alone)."""

    model_config = FROZEN
    kind: Literal["overlay"] = "overlay"
    section: str
    images: tuple[str, ...] = ()
    atlas_layers: tuple[str, ...] = (BORDERS,)
    atlas_opacity: Fraction = 0.5
    warp: Deformation = "applied"
    depth: Annotated[int, Ge(0)] = OVERLAY_DEPTH
    highlight: tuple[str, ...] = ()
    highlight_only: bool = False
    border_color: BorderColor = AUTO_BORDER_COLOR
    border_thickness: float = DEFAULT_BORDER_THICKNESS
    long_edge: Edge = None
    zoom: Window | None = None


class PlanesRequest(BaseModel):
    """*section* beside the atlas at each of *positions_mm*, at one scale, at *cutting_angles*
    (None: the section's own)."""

    model_config = FROZEN
    kind: Literal["planes"] = "planes"
    section: str
    positions_mm: Annotated[tuple[float, ...], Len(1, MAX_PLANES)]
    cutting_angles: Angles | None = None
    long_edge: Edge = None


PictureRequest = Annotated[
    AtlasRequest | SectionRequest | OverlayRequest | PlanesRequest, Field(discriminator="kind")
]
ZoomedRequest = AtlasRequest | SectionRequest | OverlayRequest


def drawn_edge(request: AtlasRequest | SectionRequest | OverlayRequest | PlanesRequest) -> int:
    """The long edge *request*'s picture is drawn at."""
    return request.long_edge or DEFAULT_EDGE_PX


def refused(error: ValidationError) -> RefusedError:
    """A request that does not validate, as the refusal a caller reads."""
    said = "; ".join(
        f"{'.'.join(str(part) for part in item['loc'][1:] or item['loc'])}: {item['msg']}"
        for item in error.errors()
    )
    return RefusedError(f"the picture cannot be drawn as asked: {said}. Nothing was drawn.")


def clamp_resolution(value: float, max_edge: int, default: int) -> tuple[int, str]:
    """``(edge, note)``: a ``resolution`` (0: *default*) held in ``MIN_RESOLUTION..max_edge``,
    and the reply's note when it was clamped. ``ValueError`` when it is not finite."""
    if not value:
        return default, ""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("resolution must be a number of pixels")
    asked = int(round(number))
    clamped = min(int(max_edge), max(MIN_RESOLUTION, asked))
    if clamped == asked:
        return asked, ""
    return clamped, f"resolution {asked} is outside {MIN_RESOLUTION}..{max_edge}; used {clamped}"


def box_window(box: Sequence[float], content: tuple[int, int]) -> tuple[float, ...]:
    """*box* ``[x0, y0, x1, y1]`` (pixels of a picture whose content is *content*) as ordered
    fractions of that content, clamped; refused without area inside it."""
    if len(box) != 4:
        raise RefusedError("zoom is four numbers [x0, y0, x1, y1] in pixels of the picture.")
    width, height = max(content[0], 1), max(content[1], 1)
    x0, x1 = sorted((min(max(box[0], 0.0), width), min(max(box[2], 0.0), width)))
    y0, y1 = sorted((min(max(box[1], 0.0), height), min(max(box[3], 0.0), height)))
    if x1 - x0 < MIN_ZOOM_PX or y1 - y0 < MIN_ZOOM_PX:
        raise RefusedError(
            f"the zoom box {list(box)} has no area inside the picture ({width} x {height} px "
            "above its caption): give [x0, y0, x1, y1] in its pixels. Nothing was drawn."
        )
    return (x0 / width, y0 / height, x1 / width, y1 / height)


def zoom_fractions(zoom: Sequence[float], shown: tuple[int, int]) -> tuple[float, ...]:
    """A pixel *zoom* on content of size *shown* as ordered fractions, clamped; empty: whole."""
    if not zoom:
        return ()
    width, height = max(int(shown[0]), 1), max(int(shown[1]), 1)
    x0, x1 = sorted((float(zoom[0]), float(zoom[2])))
    y0, y1 = sorted((float(zoom[1]), float(zoom[3])))
    return (
        min(max(x0 / width, 0.0), 1.0),
        min(max(y0 / height, 0.0), 1.0),
        min(max(x1 / width, 0.0), 1.0),
        min(max(y1 / height, 0.0), 1.0),
    )


def available_atlas_channels(ws: Workspace) -> tuple[str, ...]:
    """The atlas layers of this run's atlas: its images, then ``borders``."""
    return (*atlas_images(ws.atlas), BORDERS)


def atlas_channels(ws: Workspace, layers: Sequence[str]) -> tuple[str, ...]:
    """*layers* in the atlas's order; refuses one the atlas lacks."""
    allowed = available_atlas_channels(ws)
    unknown = [name for name in dict.fromkeys(layers) if name not in allowed]
    if unknown:
        raise RefusedError(
            f"atlas layer {', '.join(map(repr, unknown))} is not "
            f"drawn here; layers: {', '.join(allowed)}",
        )
    return tuple(name for name in allowed if name in layers)


def atlas_images_of(ws: Workspace, layers: Sequence[str]) -> tuple[str, ...]:
    """The atlas images of *layers* (all but ``borders``)."""
    return tuple(kind for kind in atlas_channels(ws, layers) if kind != BORDERS)


def atlas_name(ws: Workspace, layers: Sequence[str]) -> str:
    """How captions name the atlas images of *layers*."""
    images = atlas_images_of(ws, layers)
    if not images:
        return "lines only" if BORDERS in layers else "none"
    if len(images) == 1:
        return images[0]
    return " + ".join(f"{kind} {word}" for kind, word, _rgb in channel_colors(images))


def highlighted(ws: Workspace, highlight: Sequence[str]) -> RegionSet | None:
    """The *highlight* regions as the drawers take them (None if none)."""
    if not highlight:
        return None
    try:
        return RegionSet.of(ws.atlas, list(highlight))
    except ValueError as exc:
        raise RefusedError(message=str(exc)) from None


def shown_images(
    ws: Workspace, record: SectionRecord, images: Sequence[str]
) -> tuple[tuple[str, ...], str]:
    """``(raw names drawn together, image drawn alone)``; refuses a missing image."""
    wanted = tuple(dict.fromkeys(str(name) for name in images))
    if not wanted:
        return (), PREPROCESSED
    known = images_.image_names(ws, record)
    unknown = [name for name in wanted if name not in known]
    if unknown:
        raise RefusedError(
            f"{record.id} has no section image "
            f"{', '.join(map(repr, unknown))}; its images: {', '.join(known)}",
        )
    if len(wanted) == 1:
        return (), wanted[0]
    raw = images_.raw_names(ws, record.id)
    made = [name for name in wanted if name not in raw]
    if made:
        raise RefusedError(
            f"{made[0]!r} is a made image and is drawn alone; "
            "several images are drawn together only when all are raw channels",
        )
    if len(wanted) > MAX_OVERLAY_CHANNELS:
        raise RefusedError(f"at most {MAX_OVERLAY_CHANNELS} raw channels are drawn together")
    return wanted, ""


def section_look(ws: Workspace, record: SectionRecord, images: Sequence[str]) -> SectionLook:
    """What of *record* is drawn: one section image, raw channels, or the file's own colours
    when those channels are a colour page's red, green and blue."""
    names, image = shown_images(ws, record, images)
    if names and colour_page(ws, record.id, names):
        return FileColours()
    if names:
        return Channels(tuple(names))
    return OneImage(image or PREPROCESSED)
