"""Zoom: a box of an earlier picture, drawn again at more detail.

:func:`redraw` takes the picture's recipe (the picture index keeps it,
:mod:`langslice.job.pictures`) and a box ``[x0, y0, x1, y1]`` in that picture's
pixels (top-left origin; the caption band lies below the content, so a pixel of
the content is the picture's own). It re-runs the recipe's renderer on that box
at the picture's own long edge (:mod:`langslice.core.pictures.look`): a
section, alone or under the atlas, read again from its image file at the file's
own resolution (:mod:`langslice.core.sections.native`), a positioning picture's
sections from their working copies, the atlas past its voxels by at most
:data:`langslice.core.pictures.positioning.ATLAS_UPSAMPLE`. A zoom's recipe
holds its window as fractions of the unzoomed picture, so a zoom of a zoom (a
box in the zoomed picture's pixels) maps back onto the first picture and is
redrawn from the source again, never enlarged from the zoom.

Every zoom carries a coordinate grid labelled in the whole picture's pixels
(:mod:`langslice.core.pictures.grid`).

When the stack has changed since the picture was drawn, it is redrawn as it
was (the recipe's snapshot) and flagged ``stale``. A picture without a
recipe (the opening strips), or whose sections are no longer in the stack,
is cropped from its saved image and enlarged, ``redrawn`` False; its recipe
is a ``crop`` recipe (the box on the source picture), so a crop of a crop
maps back the same way, given the source picture again.
"""

from __future__ import annotations

import copy
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.geometry.pixel_frames import source_frame
from langslice.core.jsonable import Json
from langslice.core.pictures import look as looks
from langslice.core.pictures.captions import caption
from langslice.core.pictures.drawn import PictureNote
from langslice.core.pictures.grid import draw_grid
from langslice.core.pictures.sizes import picture_edge
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.fits.deformation import RecordStore
    from langslice.core.pictures.canvas import PanelFrame
    from langslice.core.pictures.placement import CanvasFrame

CROP_RENDERER = "crop"
MAX_CROP_ENLARGE = 4.0


@dataclass(frozen=True)
class Zoomed:
    """A zoom: the captioned picture, its index caption and recipe, whether
    it was redrawn from the source (False: cropped from the saved picture)
    and whether the stack has changed since the source picture."""

    image: Image.Image
    caption: str
    recipe: dict[str, Any]
    redrawn: bool
    stale: bool = False
    sections: tuple[str, ...] = ()
    mode: str | None = None
    um_per_px: float | None = None
    frame: CanvasFrame | None = None
    panel: PanelFrame | None = None
    deformation: str | None = None
    noted: dict[str, Any] = field(default_factory=dict)

    @property
    def note(self) -> PictureNote:
        """What the zoom shows, as the job's picture store saves it: a
        picture redrawn unchanged keeps the frame it was drawn in."""
        return PictureNote(
            sections=self.sections,
            mode=self.mode,
            frame=self.frame,
            panel=self.panel,
            deformation=self.deformation,
            extra=self.noted,
            recipe=self.recipe,
            caption=self.caption,
        )


def box_fractions(box: Sequence[float], shown: Sequence[float]) -> tuple[float, ...]:
    """*box* (``[x0, y0, x1, y1]`` pixels of a picture whose content is
    *shown* ``(width, height)``) as fractions of that content, ordered and
    clamped. :class:`Refused` for a box that is not four numbers or that
    leaves no area."""
    try:
        values = [float(v) for v in box]
    except (TypeError, ValueError):
        raise Refused(
            RefusalCode.BAD_ARGUMENT, "box must be four numbers [x0, y0, x1, y1]"
        ) from None
    if len(values) != 4:
        raise Refused(RefusalCode.BAD_ARGUMENT, "box must be four numbers [x0, y0, x1, y1]")
    width, height = max(float(shown[0]), 1.0), max(float(shown[1]), 1.0)
    x0, x1 = sorted((values[0], values[2]))
    y0, y1 = sorted((values[1], values[3]))
    out = (
        min(max(x0 / width, 0.0), 1.0),
        min(max(y0 / height, 0.0), 1.0),
        min(max(x1 / width, 0.0), 1.0),
        min(max(y1 / height, 0.0), 1.0),
    )
    if (out[2] - out[0]) * width < 2 or (out[3] - out[1]) * height < 2:
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"box {values} has no area inside the picture "
            f"({int(width)} x {int(height)} px above its caption): give a box with area "
            "inside the picture, [x0, y0, x1, y1] in its pixels",
        )
    return out


def compose(window: Sequence[float], inner: Sequence[float]) -> tuple[float, ...]:
    """*inner* (fractions of a picture drawn at *window*, itself fractions
    of the unzoomed picture; empty: whole) as fractions of the unzoomed
    picture."""
    x0, y0, x1, y1 = window if window else (0.0, 0.0, 1.0, 1.0)
    return (
        x0 + inner[0] * (x1 - x0),
        y0 + inner[1] * (y1 - y0),
        x0 + inner[2] * (x1 - x0),
        y0 + inner[3] * (y1 - y0),
    )


def _shown(recipe: dict[str, Any] | None, picture: Image.Image | None) -> tuple[float, float]:
    """The content size a box is read on: the recipe's, else the picture's."""
    held = (recipe or {}).get("shown")
    if held:
        return float(held[0]), float(held[1])
    if picture is None:
        raise Refused(RefusalCode.NOT_FOUND, "no picture to read the box on")
    return float(picture.width), float(picture.height)


def _image(picture: Image.Image | bytes | str | Path | None) -> Image.Image | None:
    if picture is None or isinstance(picture, Image.Image):
        return picture
    if isinstance(picture, bytes | bytearray):
        return Image.open(io.BytesIO(picture)).convert("RGB")
    return Image.open(picture).convert("RGB")


Redrawer = Callable[
    [dict[str, Json], Sequence[float], Workspace, Stack, "RecordStore | None", int | None],
    looks.LookPicture,
]


def _redraw_look(
    recipe: dict[str, Json],
    window: Sequence[float],
    ws: Workspace,
    state: Stack,
    store: RecordStore | None,
    edge: int | None,
) -> looks.LookPicture:
    return looks.redraw(recipe, window, ws, state, store=store, zoom_edge=edge)


def redrawers(extra: Mapping[str, Redrawer] | None = None) -> dict[str, Redrawer]:
    """The renderers a recipe can be drawn again by: ``look``'s own and the
    *extra* ones a caller names (a tool's pictures that
    :mod:`langslice.core.pictures.look` does not draw)."""
    return {looks.RENDERER: _redraw_look, **(extra or {})}


STALE_NOTE = "drawn as the stack was then; it has changed since"


def _sized(recipe: dict[str, Any], size: int | None) -> dict[str, Any]:
    """Return *recipe* asking for pictures *size* on the long edge (None: as it is)."""
    args = recipe.get("args")
    if not size or not isinstance(args, dict) or "long_edge" not in args:
        return recipe
    return {**recipe, "args": {**args, "long_edge": int(size)}}


def redraw(
    recipe: dict[str, Any] | None,
    box: Sequence[float],
    workspace: Workspace,
    *,
    state: Stack | None = None,
    store: RecordStore | None = None,
    picture: Image.Image | bytes | str | Path | None = None,
    long_edge: int | None = None,
    size: int | None = None,
    region: str = "",
    extra: Mapping[str, Redrawer] | None = None,
) -> Zoomed:
    """*box* of the picture *recipe* describes, drawn again.

    *size* is the long edge the caller chose for the new picture (None: as
    large as the picture the box was read on).

    With a recipe a renderer knows (``look``'s, or one of *extra*, renderer
    name -> :data:`Redrawer`) and the stack *state*,
    the box is redrawn from the source (*store*: an overlay's applied
    deformations); *long_edge* is a positioning zoom's long edge (None: the
    picture's own). Otherwise *picture* (the saved picture: image, bytes or
    path; for a ``crop`` recipe, the picture it was cropped from) is cropped
    and enlarged towards *long_edge* (None: the run's picture size,
    :func:`langslice.core.pictures.sizes.picture_edge`). The zoom carries its
    recipe and caption (:attr:`Zoomed.note`).

    *region* replaces *box* for an overlay: one atlas region, its entire
    bounds with a small margin and only its border. It uses the saved
    placement even when the source picture is already cropped. Other
    modes, a missing region, or both selections together are refused.
    """
    renderer = (recipe or {}).get("renderer")
    if not isinstance(region, str):
        raise Refused(RefusalCode.BAD_ARGUMENT, "region must be one atlas acronym or numeric id.")
    region = region.strip()
    if region and box:
        raise Refused(RefusalCode.BAD_ARGUMENT, "Give either box or region, not both.")
    window = None
    if region:
        if (
            recipe is None
            or renderer != looks.RENDERER
            or state is None
            or (recipe.get("args") or {}).get("mode") != "overlay"
        ):
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                "region needs an overlay picture; give an overlay's picture number.",
            )
        recipe, window = looks.overlay_region_window(workspace, state, recipe, region, store=store)
    source = _image(picture)
    known = redrawers(extra)
    if recipe is not None and renderer in known and state is not None:
        if window is None:
            inner = box_fractions(box, _shown(recipe, None))
            window = compose((recipe.get("args") or {}).get("zoom") or (), inner)
        try:
            drawn = known[renderer](
                _sized(recipe, size), window, workspace, state, store, long_edge or size
            )
        except looks.SectionGone as exc:
            if region or source is None:
                raise
            return _crop(
                None,
                box,
                source,
                long_edge or size or picture_edge(workspace),
                stale=True,
                note_text=exc.message,
            )
        image, text = drawn.image, drawn.caption
        if drawn.stale:
            image = caption(image, STALE_NOTE)
            text = f"{text}; {STALE_NOTE}"
        kept = {key: value for key, value in recipe.items() if key not in drawn.recipe}
        out_recipe = {**kept, **drawn.recipe}
        if (frame := source_frame(out_recipe)) is not None:
            draw_grid(image, frame)
        kept = drawn.note if image is drawn.image else PictureNote()
        return Zoomed(
            image=image,
            caption=text,
            recipe=out_recipe,
            redrawn=True,
            stale=drawn.stale,
            sections=drawn.sections,
            mode=drawn.mode,
            um_per_px=drawn.um_per_px,
            frame=kept.frame,
            panel=kept.panel,
            deformation=kept.deformation,
            noted=kept.extra,
        )
    if source is None:
        raise Refused(
            RefusalCode.NOT_FOUND,
            "this picture cannot be redrawn and no saved copy was given to crop",
        )
    return _crop(
        recipe,
        box,
        source,
        long_edge or size or picture_edge(workspace),
        stale=bool(
            recipe and state and recipe.get("state") and looks.changed_since(state, recipe["state"])
        ),
        note_text=STALE_NOTE,
    )


def _crop(
    recipe: dict[str, Any] | None,
    box: Sequence[float],
    source: Image.Image,
    long_edge: int,
    *,
    stale: bool = False,
    note_text: str = "",
) -> Zoomed:
    """*box* cropped from *source* and enlarged towards *long_edge* (at
    most :data:`MAX_CROP_ENLARGE`, never shrunk); *recipe* a ``crop``
    recipe when *source* is the picture an earlier crop was cut from."""
    parent = (
        (recipe or {}).get("args", {}).get("box")
        if (recipe or {}).get("renderer") == CROP_RENDERER
        else None
    )
    shown = _shown(recipe, source)
    inner = box_fractions(box, shown)
    if parent:
        px0, py0, px1, py1 = (float(v) for v in parent)
        on_source = (
            px0 + inner[0] * (px1 - px0),
            py0 + inner[1] * (py1 - py0),
            px0 + inner[2] * (px1 - px0),
            py0 + inner[3] * (py1 - py0),
        )
    else:
        on_source = (
            inner[0] * shown[0],
            inner[1] * shown[1],
            inner[2] * shown[0],
            inner[3] * shown[1],
        )
    left, top, right, bottom = (round(v) for v in on_source)
    cut = source.crop((left, top, right, bottom))
    target = float(long_edge)
    factor = max(1.0, min(target / max(cut.size), MAX_CROP_ENLARGE))
    if factor > 1.0:
        cut = cut.resize(
            (max(1, round(cut.width * factor)), max(1, round(cut.height * factor))),
            Image.Resampling.LANCZOS,
        )
    where = ", ".join(str(round(v)) for v in on_source)
    label = f"crop of an earlier picture, not redrawn: box [{where}]"
    if factor > 1.0:
        label += f", enlarged x{factor:.1f}"
    if stale:
        label += f" ({note_text})" if note_text else ""
    image = caption(cut, label)
    out_recipe = {
        **{k: v for k, v in (recipe or {}).items() if k not in ("args", "shown")},
        "renderer": CROP_RENDERER,
        "args": {"box": [round(v, 2) for v in on_source]},
        "shown": [cut.width, cut.height],
    }
    source_panels = (recipe or {}).get(
        "source_endpoint_panels", (recipe or {}).get("endpoint_panels", [])
    )
    out_recipe["source_endpoint_panels"] = copy.deepcopy(source_panels)
    panels = []
    sx, sy = (right - left) / cut.width, (bottom - top) / cut.height
    to_source = np.array([[sx, 0, left + (sx - 1) / 2], [0, sy, top + (sy - 1) / 2], [0, 0, 1.0]])
    for panel in copy.deepcopy(source_panels):
        x0, y0, x1, y1 = panel["bounds"]
        lower, upper = np.maximum([x0, y0], [left, top]), np.minimum([x1, y1], [right, bottom])
        if np.any(lower >= upper):
            continue
        panel["bounds"] = [*(lower - [left, top]) / [sx, sy], *(upper - [left, top]) / [sx, sy]]
        for key in ("pixel_to_file_fraction", "pixel_to_native", "pixel_to_render"):
            if key in panel:
                panel[key] = (np.asarray(panel[key]) @ to_source).tolist()
        panels.append(panel)
    out_recipe["endpoint_panels"] = panels
    if (frame := source_frame(out_recipe)) is not None:
        draw_grid(image, frame)
    return Zoomed(
        image=image, caption=label, recipe=out_recipe, redrawn=False, stale=stale, mode="zoom"
    )


__all__ = [
    "CROP_RENDERER",
    "Redrawer",
    "Zoomed",
    "box_fractions",
    "compose",
    "redraw",
    "redrawers",
]
