"""Damage by atlas region: what the native fits leave out, and the picture of a mark."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from langslice.core.atlas.regions import (
    SEPARATOR,
    SHOWN_TOP_BOTTOM,
    UNSIDED_PLANE,
    RegionSet,
    has_sides,
    is_shown,
    sides_for,
    split_side,
)
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.pictures.lines import AUTO_BORDER_COLOR
from langslice.core.pictures.picture import Picture
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.space import Plane

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame
    from langslice.core.stack.record_store import RecordStore
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

HATCH_COLOR = (255, 64, 160)
HATCH_SPACING_PX = 9
HATCH_WIDTH_PX = 2
HATCH_ALPHA = 0.8


def entry_key(entry: str | int) -> tuple[str, str | None]:
    """``(region lowercased, side or None)``: equal keys name the same thing."""
    region, side = split_side(entry)
    return region.lower(), side


def normalized_entries(entries: Iterable[str | int]) -> list[str]:
    """Region entries stripped, sides lowercased, blanks and case-insensitive repeats dropped."""
    out: dict[tuple[str, str | None], str] = {}
    for entry in entries:
        if not str(entry).strip():
            continue
        region, side = split_side(entry)
        if not region:
            raise ValueError(f"Region entry {str(entry)!r} names no region")
        out.setdefault(entry_key(entry), region if side is None else f"{region}{SEPARATOR}{side}")
    return list(out.values())


def checked_entries(atlas: object, regions: Sequence[str | int], plane: Plane) -> list[str]:
    """Check a section's damage marks against the atlas and return them normalized.

    *regions* are acronyms or ids, each optionally with a side
    (``"<acronym>:left"``). Refuses with ``BAD_ARGUMENT`` (a side that does not
    exist, an entry naming no region), ``NOT_FOUND`` or ``PRECONDITION`` (a
    side on a sagittal stack).
    """
    try:
        names = normalized_entries(regions)
    except ValueError as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message=str(exc)) from exc
    if not names:
        return names
    RegionSet.of(atlas, names)
    if plane == UNSIDED_PLANE and has_sides(names):
        raise RefusedError(
            RefusalCode.PRECONDITION,
            message="A sagittal section lies within one hemisphere, so a "
            "region cannot be limited to one side.",
        )
    return names


def side_pair_refusal(
    state: Stack, workspace: Workspace, section: SectionRecord, names: Sequence[str]
) -> RefusedError | None:
    """Refuse a side the section's current placement does not have.

    ``left`` and ``right`` are the animal's hemispheres and fit every
    placement. ``shown_left`` and ``shown_right`` fit where the placement runs
    the atlas midline closer to vertical, ``shown_top`` and ``shown_bottom``
    where closer to horizontal. Returns a ``PRECONDITION`` naming the pair to
    use; None when every side fits or the section has no usable placement.
    """
    from langslice.core.maps.section_maps import section_frame

    if section.transform is None:
        return None
    try:
        frame = section_frame(state, workspace, section)
    except ValueError:
        return None
    placement = frame.placement
    sides = sides_for(
        names, placement.on(workspace.atlas), placement.plane_to_pixels(frame.spacing_mm)
    )
    pair = None if sides is None else sides.shown_names
    for name in names:
        region, side = split_side(name)
        if not is_shown(side) or pair is None or side in pair:
            continue
        runs = "horizontally"
        if side in SHOWN_TOP_BOTTOM:
            runs = "vertically"
        return RefusedError(
            RefusalCode.PRECONDITION,
            message=(
                f"On this section the midline runs {runs}, so its halves "
                f"are {pair[0]!r} and {pair[1]!r}, not {side!r}: name one "
                f'of those (e.g. "{region}:{pair[0]}"), or a hemisphere '
                f'("{region}:left" or "{region}:right").'
            ),
        )
    return None


def exclusions(
    record: SectionRecord,
    restrict_to: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(restrict_to, exclude)`` one fit of *record* runs with.

    *restrict_to* (empty: every region) is kept as given. *exclude* is the
    section's marked regions, except an entry *restrict_to* names exactly (same
    region and side): an explicit request wins. Repeats are dropped.
    """
    restrict = tuple(str(name).strip() for name in restrict_to if str(name).strip())
    named = {entry_key(name) for name in restrict}
    marked = [name for name in record.damaged_regions if entry_key(name) not in named]
    seen: set[tuple[str, str | None]] = set()
    excluded: list[str] = []
    for name in marked:
        text = str(name).strip()
        if not text or entry_key(text) in seen:
            continue
        seen.add(entry_key(text))
        excluded.append(text)
    return restrict, tuple(excluded)


def marked_area(
    ws: Workspace, record: SectionRecord, frame: Frame, size: tuple[int, int]
) -> np.ndarray:
    """Bool mask of *record*'s marked regions on a picture of *size* whose content is *frame*."""
    width, height = size
    entries = list(record.damaged_regions)
    if not entries:
        return np.zeros((height, width), dtype=bool)
    if frame.atlas is None or frame.section is None:
        raise ValueError("marked_area needs a frame that shows the section on its atlas plane")
    regions = RegionSet.of(ws.atlas, entries)
    planes = frame.atlas.on(ws.atlas)
    annotation = np.asarray(planes.sample(ANNOTATION))
    sides = regions.sides_on(planes, frame.native_to_render())
    return frame.native_layer(regions.mask(annotation, sides), size)


@dataclass(frozen=True, eq=False)
class DamageHatch:
    """*record*'s marked regions as a picture layer of diagonal hatch lines."""

    ws: Workspace
    record: SectionRecord

    def paint(self, image: Image.Image, frame: Frame) -> None:
        mask = marked_area(self.ws, self.record, frame, image.size)
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
        rows, cols = np.indices(mask.shape)
        lines = mask & (((rows + cols) % HATCH_SPACING_PX) < HATCH_WIDTH_PX)
        ink = np.asarray(HATCH_COLOR, dtype=np.float32)
        pixels[lines] = pixels[lines] * (1.0 - HATCH_ALPHA) + ink * HATCH_ALPHA
        image.paste(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB"))


def beside(left: Image.Image, right: Image.Image) -> Image.Image:
    """*left* next to *right* on black, top-aligned, a thin gap between."""
    gap = 6
    height = max(left.height, right.height)
    out = Image.new("RGB", (left.width + gap + right.width, height), (0, 0, 0))
    out.paste(left.convert("RGB"), (0, 0))
    out.paste(right.convert("RGB"), (left.width + gap, 0))
    return out


def damage_picture(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    *,
    store: RecordStore | None = None,
    long_edge: int | None = None,
    border_color: str = AUTO_BORDER_COLOR,
    border_thickness: float | None = None,
) -> Picture:
    """The section's marked regions, hatched, on the section and on the atlas.

    Left: the section under its current registration (identity without a
    transform; the applied deformation from *store* when current) with faint
    atlas borders and strong outlines of the marked regions. Right: the atlas
    template at the section's position and angles, same canvas and lines. Each
    panel is *long_edge* on its long side (512 when None), captioned with the
    regions and the note. ``PRECONDITION`` for a section without marked
    regions; ``NOT_FOUND`` and the side refusals pass through.
    """
    from langslice.core.geometry.calibration import calibrate
    from langslice.core.pictures.canvas import (
        canvas_layers,
        compose_view,
        current_warp,
        stored_placement,
        transform_words,
    )
    from langslice.core.pictures.captions import caption
    from langslice.core.pictures.options import DEFAULT_BORDER_THICKNESS, Look
    from langslice.core.pictures.sizes import PICTURE_EDGES
    from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice

    entries = list(record.damaged_regions)
    if not entries:
        raise RefusedError(RefusalCode.PRECONDITION, "The section has no marked regions.")
    look = Look(
        mode="overlay",
        sections=(record.id,),
        atlas_layers=("borders",),
        atlas_opacity=0.0,
        long_edge=PICTURE_EDGES["low"][1] if long_edge is None else int(long_edge),
        highlight=tuple(entries),
        border_color=border_color,
        border_thickness=float(border_thickness or DEFAULT_BORDER_THICKNESS),
    )
    position = float(record.position_mm)
    section = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, _source = calibrate(state, ws, record, section)
    params, kind = stored_placement(record, section)
    warp = current_warp(store, state, record) if store is not None else None
    shown = canvas_layers(
        ws,
        state,
        record,
        section,
        um_per_px,
        position,
        params,
        look,
        mode="overlay",
        label=f"{record.id} damage",
        warp_record=warp,
        matrix_label=transform_words(record, kind, warp=warp is not None),
    )
    resolved = shown.border_color
    atlas_look = replace(look, atlas_layers=("template", "borders"))
    if resolved is not None:
        atlas_look = replace(atlas_look, border_color=resolved)
    atlas = canvas_layers(
        ws,
        state,
        record,
        section,
        um_per_px,
        position,
        params,
        atlas_look,
        mode="template",
        label=f"{record.id} damage",
        matrix_label=transform_words(record, kind),
    )
    panels = []
    for layers in (shown, atlas):
        image = compose_view(layers)
        DamageHatch(ws, record).paint(image, layers.frame)
        panels.append(image)
    border_word = shown.border_word

    text = (
        "marked damaged (hatched): "
        + ", ".join(entries)
        + (f"  note: {record.damage_note}" if record.damage_note else "")
        + (f"; borders {border_word}" if border_word else "")
        + "\nleft: the section under its current registration; right: the atlas"
    )
    return Picture(caption(beside(*panels), text), sections=(record.id,), mode="damage")
