"""Damage by atlas region: what the native fits leave out, and the picture of a mark."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from langslice.core.atlas.planes import ANNOTATION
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
from langslice.core.pictures.picture import Picture
from langslice.core.refusal import RefusedError
from langslice.core.sections.mask_shapes import Hatch, hatched
from langslice.core.space import Plane

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.core.pictures.frame import Frame
    from langslice.core.stack.record_store import RecordStore
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

DAMAGE_HATCH = Hatch(colour=(255, 64, 160), spacing_px=9, width_px=2, alpha=0.8)


def _distinct(entries: Iterable[str | int], *, canonical: bool) -> list[str]:
    """*entries* stripped, blanks and repeats (same region, any case, same side) dropped: as
    written, or *canonical* (``region:side``, the side lowercased)."""
    out: dict[tuple[str, str | None], str] = {}
    for entry in entries:
        if not str(entry).strip():
            continue
        region, side = split_side(entry)
        if not region and canonical:
            raise ValueError(f"Region entry {str(entry)!r} names no region")
        written = region if side is None else f"{region}{SEPARATOR}{side}"
        out.setdefault((region.lower(), side), written if canonical else str(entry).strip())
    return list(out.values())


def normalized_entries(entries: Iterable[str | int]) -> list[str]:
    """Region entries as ``mark_damage`` stores them: stripped, sides lowercased, repeats out."""
    return _distinct(entries, canonical=True)


def marked_entries(record: SectionRecord) -> tuple[str, ...]:
    """The regions marked as lost on *record*, blanks and repeats dropped."""
    return tuple(_distinct(record.damaged_regions, canonical=False))


def checked_entries(atlas: BrainAtlas, regions: Sequence[str | int], plane: Plane) -> list[str]:
    """Check a section's damage marks against the atlas and return them normalized.

    *regions* are acronyms or ids, each optionally with a side
    (``"<acronym>:left"``). Refuses a side that does not exist, an entry
    naming no region, a region the atlas lacks, or a side
    on a sagittal stack.
    """
    try:
        names = normalized_entries(regions)
    except ValueError as exc:
        raise RefusedError(message=str(exc)) from exc
    if not names:
        return names
    RegionSet.of(atlas, names)
    if plane == UNSIDED_PLANE and has_sides(names):
        raise RefusedError(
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
    where closer to horizontal. Returns the refusal naming the pair to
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
    pair = None if sides is None or sides.halves is None else sides.halves.names
    for name in names:
        region, side = split_side(name)
        if not is_shown(side) or pair is None or side in pair:
            continue
        runs = "horizontally"
        if side in SHOWN_TOP_BOTTOM:
            runs = "vertically"
        return RefusedError(
            message=(
                f"On this section the midline runs {runs}, so its halves "
                f"are {pair[0]!r} and {pair[1]!r}, not {side!r}: name one "
                f'of those (e.g. "{region}:{pair[0]}"), or a hemisphere '
                f'("{region}:left" or "{region}:right").'
            ),
        )
    return None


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


def damage_picture(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    *,
    store: RecordStore | None = None,
    long_edge: int | None = None,
) -> Picture:
    """The section's marked regions hatched on the section under its current registration
    (the applied deformation from *store*) and on the atlas template at its plane, each panel
    *long_edge* long; refused for a section without marked regions."""
    from langslice.core.geometry.calibration import calibrate
    from langslice.core.pictures.canvas import (
        canvas_layers,
        compose_view,
        current_warp,
        stored_placement,
        transform_words,
    )
    from langslice.core.pictures.captions import caption
    from langslice.core.pictures.requests import OverlayRequest
    from langslice.core.sections.images import PREVIEW_LONG_EDGE, render_slice

    entries = list(record.damaged_regions)
    if not entries:
        raise RefusedError("The section has no marked regions.")
    look = OverlayRequest(
        section=record.id, atlas_opacity=0.0, long_edge=long_edge, highlight=tuple(entries)
    )
    section = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, _source = calibrate(state, ws, record, section)
    params, kind = stored_placement(ws, state, record, section, um_per_px)
    warp = current_warp(store, state, record) if store is not None else None
    label = f"{record.id} damage"
    shown = canvas_layers(
        ws,
        state,
        record,
        section,
        um_per_px,
        params,
        look,
        mode="overlay",
        label=label,
        warp_record=warp,
        matrix_label=transform_words(record, kind, warp=warp is not None),
    )
    colour = {} if shown.border_color is None else {"border_color": shown.border_color}
    atlas_look = look.model_copy(update={"atlas_layers": ("template", "borders"), **colour})
    atlas = canvas_layers(
        ws,
        state,
        record,
        section,
        um_per_px,
        params,
        atlas_look,
        mode="template",
        label=label,
        matrix_label=transform_words(record, kind),
    )
    left, right = (compose_view(layers) for layers in (shown, atlas))
    gap = 6
    both = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)))
    for at, (image, layers) in zip(
        (0, left.width + gap), ((left, shown), (right, atlas)), strict=True
    ):
        mask = marked_area(ws, record, layers.frame, image.size)
        both.paste(hatched(image, mask, DAMAGE_HATCH).convert("RGB"), (at, 0))
    text = (
        "marked damaged (hatched): "
        + ", ".join(entries)
        + (f"  note: {record.damage_note}" if record.damage_note else "")
        + (f"; borders {shown.border_word}" if shown.border_word else "")
        + "\nleft: the section under its current registration; right: the atlas"
    )
    return Picture(caption(both, text), sections=(record.id,), mode="damage")
