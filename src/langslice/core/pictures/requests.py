"""What one ``look`` picture is asked to show: a request tagged by its ``kind``.

Each request holds only the fields its kind draws, so a field of another kind cannot be given.
A picture's recipe saves its request as ``args`` (``request.model_dump(mode="json")``); a
zoom's ``args.zoom`` is the window it shows, ``[x0, y0, x1, y1]`` fractions of the unzoomed
picture's content.
"""

from __future__ import annotations

from typing import Annotated, Literal

from annotated_types import Ge, Le, Len
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.pictures.lines import AUTO_BORDER_COLOR
from langslice.core.pictures.options import DEFAULT_BORDER_THICKNESS, Look
from langslice.core.refusal import RefusedError

MAX_PLANES = 15
"""The most positions a ``planes`` picture draws beside its section."""
MIN_ZOOM_PX = 2.0
"""The least width and height, in pixels of the unzoomed picture, a zoom box covers."""

Angles = tuple[float, float]
Edge = Annotated[int, Ge(1)] | None
"""A picture's long edge in pixels; None: the job's picture size."""
Fraction = Annotated[float, Ge(0.0), Le(1.0)]
BorderColor = Literal["auto", "black", "white"]
Deformation = Literal["applied", "none"]


def _ordered(window: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if window[2] <= window[0] or window[3] <= window[1]:
        raise ValueError("a zoom window is [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
    return window


Window = Annotated[tuple[Fraction, Fraction, Fraction, Fraction], AfterValidator(_ordered)]
"""``(x0, y0, x1, y1)``: a part of a picture as fractions of its content, ordered."""


FROZEN = ConfigDict(frozen=True, extra="forbid")


class AtlasRequest(BaseModel):
    """The atlas plane at *position_mm*: at *section*'s own plane (its position and cutting
    angles, its landmarks marked), else at *cutting_angles* (None: the stack's)."""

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

    def style(self) -> Look:
        """How the atlas is drawn."""
        return Look(
            mode="atlas",
            atlas_layers=self.atlas_layers,
            depth=self.depth,
            border_color=self.border_color,
            border_thickness=self.border_thickness,
            long_edge=self.long_edge,
        )


class SectionRequest(BaseModel):
    """One section as corrected, alone: *images* (none: ``preprocessed``)."""

    model_config = FROZEN
    kind: Literal["section"] = "section"
    section: str
    images: tuple[str, ...] = ()
    long_edge: Edge = None
    zoom: Window | None = None

    def style(self) -> Look:
        """How the section is drawn."""
        return Look(
            mode="section", sections=(self.section,), images=self.images, long_edge=self.long_edge
        )


class OverlayRequest(BaseModel):
    """One section under its registration with the atlas on it: *atlas_layers* (``borders``
    the region lines), the atlas images at *atlas_opacity* under it, the *highlight* regions'
    lines thick (with *highlight_only*, alone)."""

    model_config = FROZEN
    kind: Literal["overlay"] = "overlay"
    section: str
    images: tuple[str, ...] = ()
    atlas_layers: tuple[str, ...] = ("borders",)
    atlas_opacity: Fraction = 0.5
    warp: Deformation = "applied"
    depth: Annotated[int, Ge(0)] = OVERLAY_DEPTH
    highlight: tuple[str, ...] = ()
    highlight_only: bool = False
    border_color: BorderColor = AUTO_BORDER_COLOR
    border_thickness: float = DEFAULT_BORDER_THICKNESS
    long_edge: Edge = None
    zoom: Window | None = None

    def style(self) -> Look:
        """How the section and the atlas are drawn."""
        return Look(
            mode="overlay",
            sections=(self.section,),
            images=self.images,
            atlas_layers=self.atlas_layers,
            atlas_opacity=self.atlas_opacity,
            warp=self.warp,
            long_edge=self.long_edge,
            highlight=self.highlight,
            region_only=self.highlight_only,
            depth=self.depth,
            border_color=self.border_color,
            border_thickness=self.border_thickness,
        )


class PlanesRequest(BaseModel):
    """*section* beside the atlas at each of *positions_mm*, every tile at one scale, at
    *cutting_angles* (None: the section's own)."""

    model_config = FROZEN
    kind: Literal["planes"] = "planes"
    section: str
    positions_mm: Annotated[tuple[float, ...], Len(1, MAX_PLANES)]
    cutting_angles: Angles | None = None
    long_edge: Edge = None


PictureRequest = Annotated[
    AtlasRequest | SectionRequest | OverlayRequest | PlanesRequest, Field(discriminator="kind")
]
"""One picture's request, its kind telling which."""

ZoomedRequest = AtlasRequest | SectionRequest | OverlayRequest
"""A request whose picture can show part of itself (``zoom``)."""


def refused(error: ValidationError) -> RefusedError:
    """A request that does not validate, as the refusal a caller reads."""
    said = "; ".join(
        f"{'.'.join(str(part) for part in item['loc'][1:] or item['loc'])}: {item['msg']}"
        for item in error.errors()
    )
    return RefusedError(f"the picture cannot be drawn as asked: {said}. Nothing was drawn.")


def box_window(box: tuple[float, ...], content: tuple[int, int]) -> tuple[float, ...]:
    """*box* ``[x0, y0, x1, y1]`` (pixels of a picture whose content is *content* wide and high)
    as ordered fractions of that content, clamped to it; refused without area inside it."""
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


__all__ = [
    "MAX_PLANES",
    "AtlasRequest",
    "OverlayRequest",
    "PictureRequest",
    "PlanesRequest",
    "SectionRequest",
    "Window",
    "ZoomedRequest",
    "box_window",
    "refused",
]
