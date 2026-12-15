"""Damage by atlas region: what the native fits leave out, and the picture of a mark.

A section's damage is the atlas regions whose tissue it is missing, or has
folded over other anatomy (``Section.damaged_regions``):
acronyms or ids, each optionally one side (``"<acronym>:left"``,
:mod:`langslice.core.atlas.regions`, the section's displayed left and right).
Named by atlas region, a mark moves with the registration. The STalign,
emlddmm and SPOmiAlign fits read it (a section frame's damage zone, from
:func:`exclusions`) and leave its regions out without the caller repeating
them; ``langslice.register``
reads no mark (its ``moving_mask`` says what it leaves out).

:func:`damage_picture` shows a mark: the marked regions hatched on the
section under its current registration (stored transform and applied
deformation) and on the atlas at the section's plane, side by side, on one
canvas and one crop, so the two panels match pixel for pixel.
"""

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
from langslice.core.stack.record_store import fit_grid

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame
    from langslice.core.stack.record_store import RecordStore
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

HATCH_COLOR = (255, 64, 160)
HATCH_SPACING_PX = 9
HATCH_WIDTH_PX = 2
HATCH_ALPHA = 0.8


def entry_key(entry: str | int) -> tuple[str, str | None]:
    """``(region lowercased, side or None)``: two entries name the same thing
    exactly when their keys are equal. ``ValueError`` for an unknown side."""
    region, side = split_side(entry)
    return region.lower(), side


def normalized_entries(entries: Iterable[str | int]) -> list[str]:
    """Region entries stripped, the side lowercased (``"<acronym>:left"``),
    blanks and repeats (case-insensitive) dropped, in order. ``ValueError``
    for an unknown side."""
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
    """Check region entries against the atlas and return them normalized.

    The one check of a section's damage marks, whoever gives them (the
    agent's ``mark_damage``, a host's ``inputs.damaged_regions``).

    Parameters
    ----------
    atlas
        The job's atlas.
    regions
        Acronyms or ids, each optionally with a side (``"<acronym>:left"``).
    plane
        The stack's plane: a side on a sagittal stack is refused.

    Returns
    -------
    list of str
        The entries as :func:`normalized_entries` gives them.

    Raises
    ------
    RefusedError
        ``BAD_ARGUMENT`` (a side that does not exist, an entry naming no
        region), ``NOT_FOUND``, ``PRECONDITION`` (a side on a sagittal
        stack).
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
    state: Stack, workspace: Workspace, section: Section, names: Sequence[str]
) -> RefusedError | None:
    """Refuse a side the section's current placement does not have.

    ``left`` and ``right`` are the animal's hemispheres and fit every
    placement. A half of the picture is the section's as it is shown:
    ``shown_left`` and ``shown_right`` where its placement runs the atlas
    midline closer to vertical, ``shown_top`` and ``shown_bottom`` where
    closer to horizontal.

    Parameters
    ----------
    state
        The stack the section is in.
    workspace
        The job's workspace: its atlas and the section's files.
    section
        The section the entries mark.
    names
        Normalized region entries.

    Returns
    -------
    RefusedError or None
        ``PRECONDITION`` naming the pair to use; None when every side
        fits, or the section has no usable placement (not checked).
    """
    try:
        grid = fit_grid(state, workspace, section)
    except ValueError:
        return None
    placement = grid.placement
    sides = sides_for(
        names, placement.on(workspace.atlas), placement.plane_to_pixels(grid.mm_per_px)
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
    record: Section,
    restrict_to: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(restrict_to, exclude)`` one fit of *record* runs with.

    *restrict_to* (a fit by these regions only; empty: every region) is kept as
    given. *exclude* is the section's marked regions, except a marked entry
    that *restrict_to* names exactly (same region, same side or none): an
    explicit request for that region wins. Repeats are dropped
    (case-insensitive). Every fit takes its regions through here.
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


def marked_area(ws: Workspace, record: Section, frame: Frame, size: tuple[int, int]) -> np.ndarray:
    """Where *record*'s marked regions fall on a picture of *size* whose
    content is *frame* (a placement picture of the section): bool, True
    inside the marked regions (nearest native pixel, as the labels layer),
    all False without marks or off the content."""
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
    """*record*'s marked regions as a picture layer
    (:class:`~langslice.core.pictures.layer.Layer`): diagonal
    :data:`HATCH_COLOR` lines inside them, the tissue visible between."""

    ws: Workspace
    record: Section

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
    record: Section,
    *,
    store: RecordStore | None = None,
    long_edge: int | None = None,
    border_color: str = AUTO_BORDER_COLOR,
    border_thickness: float | None = None,
) -> Picture:
    """The section's marked regions, hatched, on the section and on the atlas.

    Left: the section under its current registration (the stored transform,
    identity without; the applied deformation from *store*, a
    ``deformation.RecordStore``, when it is current) with the atlas borders
    faint and the marked regions' outlines strong. Right: the atlas template
    at the section's position and angles, on the same canvas and crop, with
    the same lines. Inside the marked regions both panels carry diagonal
    :data:`HATCH_COLOR` lines, the tissue visible between them. Each panel
    is *long_edge* on its long side (512 pixels
    when None). Captioned with the marked regions and the note.

    :class:`RefusedError` ``PRECONDITION`` for one without marked regions;
    ``NOT_FOUND`` (unknown regions) and the side refusals (a side the
    placement cannot define) pass through.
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
