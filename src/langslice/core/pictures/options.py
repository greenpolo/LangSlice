"""The one picture request, :class:`Look`.

A :class:`Look` is what one picture call asks for, ``look``'s arguments with
the sections resolved to filenames, and the border style. Every drawer takes
it (``look``'s pictures, :mod:`langslice.core.pictures.look`; the placement
canvas, :mod:`langslice.core.pictures.canvas`; the section and atlas
pictures, :mod:`langslice.core.pictures.panels`; damage pictures) and reads
what it shows from it:

- ``mode`` is the preset of what is drawn (``section``, ``atlas``,
  ``overlay``, ``positioning``, ``planes``).
- ``images`` is what of the SECTION is shown (:meth:`Look.shown_images`): one
  section image alone, in gray (:mod:`langslice.core.sections.images`;
  empty is ``preprocessed``, what every fit reads by default), or several raw
  channels added in distinct colours with automatic contrast (ABBA's
  multichannel display, :mod:`langslice.core.sections.channels`).
- ``atlas_layers`` is what of the ATLAS is shown (:meth:`Look.atlas_channels`):
  any of the atlas's images (``template`` and the additional references the
  BrainGlobe atlas ships, by name, :mod:`langslice.core.atlas.images`) and
  ``borders`` (the region lines); None is the mode's default. Images are
  drawn under the section at ``atlas_opacity`` (overlay) or as the atlas
  picture; two images are added in two colours. No ``borders``, no lines.
- ``highlight`` (one side allowed, ``"<acronym>:left"``), ``region_only``
  (only their outlines), ``depth``, ``border_color``, ``border_thickness``,
  ``zoom`` (``[x0, y0, x1, y1]`` fractions of the picture the same request
  draws unzoomed), ``warp`` (draw the applied deformation, or ``none`` for the
  linear placement alone) and ``long_edge``.

A request belongs to one call: nothing here writes state.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from langslice.core.atlas.images import atlas_images
from langslice.core.atlas.levels import OVERLAY_DEPTH
from langslice.core.atlas.regions import RegionSet
from langslice.core.pictures.lines import AUTO_BORDER_COLOR
from langslice.core.pictures.sizes import picture_edge
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections import images as images_
from langslice.core.sections.channels import channel_colors, colour_words
from langslice.core.sections.images import PREPROCESSED, SectionLook
from langslice.core.stack.section import Section
from langslice.core.workspace import Workspace

BORDERS = "borders"
MAX_OVERLAY_CHANNELS = 6
DEFAULT_ATLAS_OPACITY = 0.5
DEFAULT_BORDER_THICKNESS = 1.0
ATLAS_LAYER_DEFAULTS: dict[str, tuple[str, ...]] = {
    "section": (),
    "atlas": ("template",),
    "overlay": ("borders",),
    "positioning": ("template",),
}
SPARSE_FIELDS = (
    "region_only",
    "layers",
    "registrations",
    "cutting_angles",
    "border_color",
    "border_thickness",
)


def zoom_fractions(
    zoom: tuple[float, ...] | list[float], shown: tuple[int, int]
) -> tuple[float, ...]:
    """A pixel zoom as fractions of the content it was read on.

    *zoom* is ``[x0, y0, x1, y1]`` in pixels of the picture the call returns
    unzoomed (top-left origin, x right, y down; the caption band is below
    the content, so a picture pixel is the content's own) and *shown* that
    picture's content size ``(width, height)``. The corners are ordered and
    clamped to the content; empty is the whole picture, ``()``.
    """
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


def _listed(value: Any) -> Any:
    """Tuples (nested) as lists, for JSON."""
    return [_listed(item) for item in value] if isinstance(value, tuple) else value


def _tupled(value: Any) -> Any:
    """Lists (nested) as tuples, as a request holds them."""
    return tuple(_tupled(item) for item in value) if isinstance(value, list) else value


@dataclass(frozen=True)
class Look:
    """One picture request (module text)."""

    mode: str
    sections: tuple[str, ...] = ()
    positions_mm: tuple[float, ...] = ()
    images: tuple[str, ...] = ()
    atlas_layers: tuple[str, ...] | None = None
    atlas_opacity: float | None = None
    warp: str = "applied"
    long_edge: int | None = None
    zoom: tuple[float, ...] = ()
    part: int | None = None
    highlight: tuple[str, ...] = ()
    region_only: bool = False
    layers: tuple[str, ...] = ()
    depth: int = OVERLAY_DEPTH
    registrations: tuple[tuple[str, int, bool], ...] = ()
    cutting_angles: tuple[float, float] | None = None
    border_color: str = AUTO_BORDER_COLOR
    border_thickness: float = DEFAULT_BORDER_THICKNESS

    def registration_of(self, section: str) -> tuple[int, bool] | None:
        """``(number, held)`` of the registration *section* is drawn under,
        when the request names one."""
        for name, number, held in self.registrations:
            if name == section:
                return number, held
        return None

    def args(self) -> dict[str, Any]:
        """The request as a recipe's ``args`` (JSON); the fields of
        :data:`SPARSE_FIELDS` only when not their default."""
        return {
            name.name: _listed(getattr(self, name.name))
            for name in fields(self)
            if name.name not in SPARSE_FIELDS or getattr(self, name.name) != name.default
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> Look:
        """The request a recipe's ``args`` hold."""
        unknown = sorted(set(args) - set(cls.__dataclass_fields__))
        if unknown:
            raise RefusedError(
                RefusalCode.STALE_INPUT,
                f"Unknown picture recipe key(s) {unknown} (views.jsonl)",
            )
        return cls(**{name: _tupled(value) for name, value in args.items()})

    def edge(self, ws: Workspace) -> int:
        """The long edge the pictures are drawn at."""
        return int(self.long_edge or picture_edge(ws))

    @property
    def outlines(self) -> str:
        """Which atlas lines ``borders`` draws: ``all``, or ``none`` when only
        the highlighted regions' are."""
        return "none" if self.region_only else "all"

    def shown_images(self, ws: Workspace, record: Section) -> tuple[tuple[str, ...], str]:
        """``(raw names drawn together, image drawn alone)`` for *record*: the
        ``preprocessed`` image by default, one named image alone, or several
        raw channels together; ``RefusedError`` for an image it lacks."""
        wanted = tuple(dict.fromkeys(str(name) for name in self.images))
        if not wanted:
            return (), PREPROCESSED
        known = images_.image_names(ws, record)
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                f"{record.id} has no section image "
                f"{', '.join(map(repr, unknown))}; its images: {', '.join(known)}",
            )
        if len(wanted) == 1:
            return (), wanted[0]
        raw = images_.raw_names(ws, record.id)
        made = [name for name in wanted if name not in raw]
        if made:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{made[0]!r} is a made image and is drawn alone; "
                "several images are drawn together only when all are raw channels",
            )
        if len(wanted) > MAX_OVERLAY_CHANNELS:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"at most {MAX_OVERLAY_CHANNELS} raw channels are drawn together",
            )
        return wanted, ""

    def section_look(self, ws: Workspace, record: Section) -> SectionLook:
        """What of *record* is drawn: ``preprocessed`` (None), another section
        image alone, or the raw channels together."""
        names, image = self.shown_images(ws, record)
        if names:
            return {"overlay": list(names)}
        if image and image != PREPROCESSED:
            return {"image": image}
        return None

    def section_tag(self, ws: Workspace, record: Section) -> str:
        """Caption fragment naming what of the section is shown: the section
        image, or the raw channels in their colours."""
        names, image = self.shown_images(ws, record)
        if names:
            return "  [raw " + colour_words(names) + "]"
        return f"  [{image or PREPROCESSED}]"

    def atlas_channels(self, ws: Workspace) -> tuple[str, ...]:
        """The atlas layers drawn, in the order the atlas lists them (the
        mode's default when none are asked); ``RefusedError`` for one the
        atlas lacks."""
        if self.atlas_layers is None:
            return ATLAS_LAYER_DEFAULTS.get(self.mode, ())
        layers = tuple(dict.fromkeys(str(v) for v in self.atlas_layers))
        allowed = available_atlas_channels(ws)
        unknown = [name for name in layers if name not in allowed]
        if unknown:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                f"atlas layer {', '.join(map(repr, unknown))} is not "
                f"drawn here; layers: {', '.join(allowed)}",
            )
        return tuple(name for name in allowed if name in layers)

    def atlas_picture_layers(self, ws: Workspace) -> tuple[str, ...]:
        """The atlas images drawn (the atlas layers but ``borders``)."""
        return tuple(kind for kind in self.atlas_channels(ws) if kind != BORDERS)

    def borders(self, ws: Workspace) -> bool:
        """Whether the atlas region lines are drawn."""
        return BORDERS in self.atlas_channels(ws)

    def opacity(self, ws: Workspace) -> float:
        """The atlas images' opacity under the section: as asked, else
        :data:`DEFAULT_ATLAS_OPACITY` when an image is drawn, else 0."""
        if self.atlas_opacity is not None:
            return float(self.atlas_opacity)
        return DEFAULT_ATLAS_OPACITY if self.atlas_picture_layers(ws) else 0.0

    def regions(self, ws: Workspace) -> RegionSet | None:
        """The highlighted regions as the drawers take them (None when it
        names none); ``RefusedError`` ``NOT_FOUND``."""
        if not self.highlight:
            return None
        try:
            return RegionSet.of(ws.atlas, list(self.highlight))
        except ValueError as exc:
            raise RefusedError(RefusalCode.NOT_FOUND, message=str(exc)) from None

    def atlas_name(self, ws: Workspace) -> str:
        """How captions name the atlas picture."""
        images = self.atlas_picture_layers(ws)
        if not images:
            return "lines only" if self.borders(ws) else "none"
        if len(images) == 1:
            return images[0]
        return " + ".join(f"{kind} {word}" for kind, word, _rgb in channel_colors(images))


def available_atlas_channels(ctx: Workspace) -> tuple[str, ...]:
    """The atlas channels of this run's atlas: its images
    (:func:`langslice.core.atlas.images.atlas_images`), then ``borders``."""
    return (*atlas_images(ctx.atlas), BORDERS)


__all__ = [
    "BORDERS",
    "Look",
    "available_atlas_channels",
    "zoom_fractions",
]
