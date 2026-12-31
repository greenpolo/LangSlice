"""What one picture is asked to show: a request tagged by its ``kind``. A saved picture's
recipe holds it as ``args``; ``args.zoom`` is the window shown, ``[x0, y0, x1, y1]`` fractions
of the unzoomed picture's content."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Annotated, Literal

from annotated_types import Ge, Le, Len
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from langslice.core.atlas.images import atlas_images
from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.atlas.regions import RegionSet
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
MIN_RESOLUTION = 128
MAX_IMAGES_PER_CALL = 4
MAX_OVERLAY_CHANNELS = 6
MIN_ZOOM_PX = 2.0
BORDERS = "borders"

Angles = tuple[float, float]
Fraction = Annotated[float, Ge(0.0), Le(1.0)]
BorderColor = Literal["auto", "black", "white"]
Thickness = Annotated[float, Ge(0.25), Le(8.0)]
Depth = Annotated[int, Ge(0)]


def _ordered(window: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if window[2] <= window[0] or window[3] <= window[1]:
        raise ValueError("a zoom window is [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
    return window


Window = Annotated[tuple[Fraction, Fraction, Fraction, Fraction], AfterValidator(_ordered)]


class _Request(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    long_edge: Annotated[int, Ge(1)] | None = None

    @property
    def edge(self) -> int:
        """The long edge the picture is drawn at."""
        return self.long_edge or DEFAULT_EDGE_PX


class AtlasRequest(_Request):
    """The atlas plane at *position_mm*: at *section*'s own plane (its landmarks marked), else
    at *cutting_angles* (None: the stack's)."""

    kind: Literal["atlas"] = "atlas"
    position_mm: float
    section: str | None = None
    cutting_angles: Angles | None = None
    atlas_layers: tuple[str, ...] = ("template",)
    depth: Depth = OVERLAY_DEPTH
    border_color: BorderColor = "auto"
    border_thickness: Thickness = 1.0
    zoom: Window | None = None


class SectionRequest(_Request):
    """One section as corrected, alone: *images* (none: ``preprocessed``)."""

    kind: Literal["section"] = "section"
    section: str
    images: tuple[str, ...] = ()
    zoom: Window | None = None


class OverlayRequest(_Request):
    """One section under its registration with *atlas_layers* on it (``borders`` the region
    lines), the atlas images at *atlas_opacity*, the *highlight* regions thick (with
    *highlight_only*, alone)."""

    kind: Literal["overlay"] = "overlay"
    section: str
    images: tuple[str, ...] = ()
    atlas_layers: tuple[str, ...] = (BORDERS,)
    atlas_opacity: Fraction = 0.5
    warp: Literal["applied", "none"] = "applied"
    depth: Depth = OVERLAY_DEPTH
    highlight: tuple[str, ...] = ()
    highlight_only: bool = False
    border_color: BorderColor = "auto"
    border_thickness: Thickness = 1.0
    zoom: Window | None = None


class PlanesRequest(_Request):
    """*section* beside the atlas at each of *positions_mm*, at one scale, at *cutting_angles*
    (None: the section's own)."""

    kind: Literal["planes"] = "planes"
    section: str
    positions_mm: Annotated[tuple[float, ...], Len(1, 15)]
    cutting_angles: Angles | None = None


PictureRequest = Annotated[
    AtlasRequest | SectionRequest | OverlayRequest | PlanesRequest, Field(discriminator="kind")
]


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
    if not math.isfinite(float(value)):
        raise ValueError("resolution must be a number of pixels")
    asked = int(round(float(value)))
    clamped = min(int(max_edge), max(MIN_RESOLUTION, asked))
    if clamped == asked:
        return asked, ""
    return clamped, f"resolution {asked} is outside {MIN_RESOLUTION}..{max_edge}; used {clamped}"


def zoom_fractions(zoom: Sequence[float], shown: tuple[int, int]) -> tuple[float, ...]:
    """A pixel *zoom* on content of size *shown* as ordered fractions, clamped; empty: whole."""
    if not zoom:
        return ()
    width, height = max(int(shown[0]), 1), max(int(shown[1]), 1)
    x0, x1 = sorted((float(zoom[0]), float(zoom[2])))
    y0, y1 = sorted((float(zoom[1]), float(zoom[3])))
    return tuple(
        min(max(value, 0.0), 1.0) for value in (x0 / width, y0 / height, x1 / width, y1 / height)
    )


def box_window(box: Sequence[float], content: tuple[int, int]) -> tuple[float, ...]:
    """*box* ``[x0, y0, x1, y1]`` (pixels of a picture whose content is *content*) as ordered
    fractions of that content, clamped; refused without area inside it."""
    if len(box) != 4:
        raise RefusedError("zoom is four numbers [x0, y0, x1, y1] in pixels of the picture.")
    width, height = max(content[0], 1), max(content[1], 1)
    window = zoom_fractions(box, (width, height))
    if (window[2] - window[0]) * width < MIN_ZOOM_PX or (window[3] - window[1]) * height < (
        MIN_ZOOM_PX
    ):
        raise RefusedError(
            f"the zoom box {list(box)} has no area inside the picture ({width} x {height} px "
            "above its caption): give [x0, y0, x1, y1] in its pixels. Nothing was drawn."
        )
    return window


def available_atlas_channels(ws: Workspace) -> tuple[str, ...]:
    """The atlas layers of this run's atlas: its images, then ``borders``."""
    return (*atlas_images(ws.atlas), BORDERS)


def atlas_channels(ws: Workspace, layers: Sequence[str]) -> tuple[str, ...]:
    """*layers* in the atlas's order; refuses one the atlas lacks."""
    allowed = available_atlas_channels(ws)
    unknown = [name for name in dict.fromkeys(layers) if name not in allowed]
    if unknown:
        raise RefusedError(
            f"atlas layer {', '.join(map(repr, unknown))} is not drawn here; layers: "
            f"{', '.join(allowed)}"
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
            f"{record.id} has no section image {', '.join(map(repr, unknown))}; its images: "
            f"{', '.join(known)}"
        )
    if len(wanted) == 1:
        return (), wanted[0]
    raw = images_.raw_names(ws, record.id)
    made = [name for name in wanted if name not in raw]
    if made:
        raise RefusedError(
            f"{made[0]!r} is a made image and is drawn alone; several images are drawn "
            "together only when all are raw channels"
        )
    if len(wanted) > MAX_OVERLAY_CHANNELS:
        raise RefusedError(f"at most {MAX_OVERLAY_CHANNELS} raw channels are drawn together")
    return wanted, ""


def section_look(ws: Workspace, record: SectionRecord, images: Sequence[str]) -> SectionLook:
    """What of *record* is drawn: one image, raw channels, or the file's own colours when those
    channels are a colour page's red, green and blue."""
    names, image = shown_images(ws, record, images)
    if names and colour_page(ws, record.id, names):
        return FileColours()
    if names:
        return Channels(tuple(names))
    return OneImage(image or PREPROCESSED)
