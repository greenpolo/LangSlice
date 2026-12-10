"""The atlas tools: ``grep_atlas`` and ``grep_atlas_view``. Reads, never writes.

:func:`grep_atlas_tool` searches the region hierarchy like text and names the
region drawn at points of saved pictures (:func:`search_regions`);
:func:`grep_atlas_view_tool` draws the atlas with only named regions' borders
(:func:`draw_regions`). Each tool function takes the run and the model's
arguments and returns the reply.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image

from langslice.core.atlas.borders import atlas_um_per_px
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.regions import RegionSet, has_sides
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.atlas.search import (
    GREP_ATLAS_LIMIT,
)
from langslice.core.atlas.tree import structure_table
from langslice.core.pictures import look as looks
from langslice.core.pictures.atlas_plane import atlas_section
from langslice.core.pictures.captions import (
    angles_label,
    caption,
    view_angles_label,
)
from langslice.core.pictures.options import default_options
from langslice.core.pictures.panels import (
    atlas_caption,
    framed_atlas,
    regions_in_plane,
)
from langslice.core.pictures.positioning import ATLAS_UPSAMPLE
from langslice.core.pictures.sizes import picture_edge
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.stack.section import Angles
from langslice.core.stack.stack import Stack
from langslice.tools.looking.look import not_shown, save_pictures, split_shown

if TYPE_CHECKING:
    from langslice.core.fits.deformation import RecordStore
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

REGIONS_RENDERER = "grep_atlas_view"


MAX_POINTS = GREP_ATLAS_LIMIT


def plane_annotation(workspace: Workspace, plane: dict[str, Any]) -> np.ndarray:
    """The annotation slice of a section's atlas *plane* (``position_mm``,
    ``plane``, optional ``angles``: ``landmarks.plane_context``), in atlas-native pixels."""

    angles = plane.get("angles") or [0, 0]
    return AtlasPlanes.at(
        workspace.atlas,
        plane["plane"],
        float(plane["position_mm"]),
        float(angles[0]),
        float(angles[1]),
    ).sample(ANNOTATION)


def label_at(annotation: np.ndarray, native_xy: Sequence[float] | np.ndarray) -> int | None:
    """The annotation id at atlas-native point *native_xy*; None off the slice."""
    c, r = int(np.rint(native_xy[0])), int(np.rint(native_xy[1]))
    if 0 <= r < annotation.shape[0] and 0 <= c < annotation.shape[1]:
        return int(annotation[r, c])
    return None


def region_words(structures: dict[int, Any], label: int) -> str:
    """``ACRONYM (name)`` of annotation id *label*."""
    entry = structures.get(label)
    return f"{entry['acronym']} ({entry['name']})" if entry is not None else f"region {label}"


@dataclass(frozen=True)
class RegionsView:
    """What :func:`draw_regions` showed (the shape of
    :class:`langslice.tools.looking.look.Looked`, with the regions)."""

    pictures: list[Image.Image] = field(default_factory=list)
    entries: list[dict[str, Any]] = field(default_factory=list)
    not_shown: list[dict[str, Any]] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)
    regions_not_in_plane: dict[str, list[str]] = field(default_factory=dict)
    clamped: list[tuple[float, float]] = field(default_factory=list)


def _resolved(
    workspace: Workspace,
    state: Stack,
    regions: object,
) -> RegionSet:
    """The regions as asked, resolved against the atlas. Refused:
    ``BAD_ARGUMENT``, ``PRECONDITION``, ``NOT_FOUND``."""
    from langslice.core.sections.damage import normalized_entries

    if isinstance(regions, (str, bytes)) or not isinstance(regions, Sequence):
        raise Refused(
            RefusalCode.BAD_ARGUMENT, message="regions is a list of acronyms, names or ids."
        )
    try:
        names = normalized_entries(str(entry) for entry in regions)
    except ValueError as exc:
        raise Refused(RefusalCode.BAD_ARGUMENT, message=str(exc)) from exc
    if not names:
        raise Refused(RefusalCode.BAD_ARGUMENT, message="Name at least one region.")
    if not structure_table(workspace.atlas):
        raise Refused(RefusalCode.PRECONDITION, message="This atlas has no region hierarchy.")
    found = RegionSet.of(workspace.atlas, names)
    if state.plane == "sagittal" and has_sides(names):
        raise Refused(
            RefusalCode.PRECONDITION,
            message="A sagittal section lies within one hemisphere, so a "
            "region cannot be limited to one side.",
        )
    return found


def _zoom_pixels(window: Sequence[float], size: tuple[float, float]) -> tuple[float, ...]:
    if not window:
        return ()
    return (window[0] * size[0], window[1] * size[1], window[2] * size[0], window[3] * size[1])


def _region_picture(
    workspace: Workspace,
    state: Stack,
    regions: RegionSet,
    position_mm: float,
    long_edge: int,
    angles: Angles,
    *,
    window: Sequence[float] = (),
    base: tuple[int, int] | None = None,
    base_um: float | None = None,
) -> looks.LookPicture:
    """The atlas template at *position_mm* and the stack's view *angles*, the
    only *regions* outlined; at *window* (fractions of the
    unzoomed picture) when given."""
    options = replace(
        default_options("template", atlas_channels=("template",), long_edge=long_edge),
        regions=regions,
    )
    voxel = atlas_um_per_px(workspace.atlas)
    if base is None or base_um is None:
        whole = framed_atlas(workspace, state, position_mm, options, angles=angles)
        native = atlas_section(workspace, state, position_mm, frame=True, angles=angles)
        base, base_um = whole.size, voxel * max(native.size) / max(whole.size)
    tag = ""
    if window:
        extent = max((window[2] - window[0]) * base[0], (window[3] - window[1]) * base[1])
        um = max(base_um * extent / long_edge, voxel / ATLAS_UPSAMPLE)
        at_um = (base[0] * base_um / um, base[1] * base_um / um)
        options = replace(options, zoom=_zoom_pixels(window, at_um))
        picture = framed_atlas(workspace, state, position_mm, options, angles=angles, um_per_px=um)
        tag = f"zoom x{max(picture.size) / max(extent, 1e-9):.1f}  "
    else:
        picture = framed_atlas(workspace, state, position_mm, options, angles=angles)
        um = base_um
    names = ", ".join(regions.names)
    median = state.drawn_at_median(angles)
    plane = (
        view_angles_label(angles, median=True)
        if median
        else f"{angles_label(angles)} (the stack's cutting angles)"
    )
    text = f"atlas at {position_mm:.2f} mm{plane}; {um:.1f} um/px; regions highlighted: {names}" + (
        f"; borders {picture.border_word}" if picture.border_word else ""
    )
    image = caption(
        picture.image,
        tag + atlas_caption(state, position_mm, options, angles=angles, median=median),
    )
    args = {
        "mode": "atlas",
        "regions": list(regions.names),
        "positions_mm": [float(position_mm)],
        "long_edge": int(long_edge),
        "zoom": [float(v) for v in window],
    }
    recipe = {
        "renderer": REGIONS_RENDERER,
        "args": args,
        "state": looks.snapshot(state, [], view_angles=True),
        "base": [int(base[0]), int(base[1])],
        "shown": [int(picture.size[0]), int(picture.size[1])],
        "um_per_px": round(um, 4),
    }
    return looks.LookPicture(
        image=image,
        caption=text,
        recipe=recipe,
        sections=(),
        mode="atlas",
        um_per_px=um,
        extra={"position_mm": float(position_mm)},
        noted={"position_mm": float(position_mm)},
    )


def redraw_regions(
    recipe: dict[str, Any],
    window: Sequence[float],
    workspace: Workspace,
    state: Stack,
    store: RecordStore | None,
    zoom_edge: int | None,
) -> looks.LookPicture:
    """:func:`langslice.core.pictures.zoom.redraw`'s redrawer for a
    ``grep_atlas_view``
    recipe: the picture drawn again at *window*, from the stack as it was."""
    args = recipe["args"]
    held = recipe.get("state") or {}
    stale = bool(held) and looks.changed_since(state, held)
    drawn = looks.restored(state, held) if stale else state
    angles = held.get("view_angles")
    base, shown, um = recipe.get("base"), recipe.get("shown"), recipe.get("um_per_px")
    base_um = None
    if um is not None and base and shown:
        earlier = args.get("zoom") or []
        extent = (
            max((earlier[2] - earlier[0]) * base[0], (earlier[3] - earlier[1]) * base[1])
            if earlier
            else max(shown)
        )
        base_um = float(um) * extent / max(max(shown), 1)
    given: object = cast("object", args["regions"])
    regions = _resolved(workspace, drawn, given)
    position = float(args["positions_mm"][0])
    picture = _region_picture(
        workspace,
        drawn,
        regions,
        position,
        int(args.get("long_edge") or picture_edge(workspace)),
        (float(angles[0]), float(angles[1])) if angles else drawn.view_angles,
        window=window,
        base=(int(base[0]), int(base[1])) if base else None,
        base_um=base_um,
    )
    return replace(picture, stale=stale)


def draw_regions(
    job: Job,
    workspace: Workspace,
    regions: Sequence[str],
    positions_mm: Sequence[float],
    angles: tuple[float, float] | None = None,
) -> RegionsView:
    """The atlas template at each of *positions_mm* (clamped into the atlas
    range), at *angles* ``(pitch_deg, yaw_deg)`` (None: the stack's cutting
    angles, ``Stack.view_angles``), with only the borders of *regions* drawn.
    A region may name a hemisphere of the animal (``"<acronym>:left"``).

    Each picture is saved like a ``look`` picture (recipe, caption, number),
    so it can be zoomed. At most ``Job.picture_cap`` (None: all)
    are shown; the rest are ``not_shown``. ``regions_not_in_plane`` names, per
    position, the regions with no pixel in that plane. Refused: ``BAD_ARGUMENT``,
    ``NOT_FOUND``, ``PRECONDITION`` (including a side the picture does not
    have: its message names the pair to use).
    """
    state = job.state
    resolved = _resolved(workspace, state, regions)
    if isinstance(positions_mm, (str, bytes)) or not isinstance(positions_mm, Sequence):
        raise Refused(RefusalCode.BAD_ARGUMENT, message="positions_mm is a list of numbers.")
    try:
        asked = [float(v) for v in positions_mm]
    except (TypeError, ValueError):
        raise Refused(RefusalCode.BAD_ARGUMENT, message="positions_mm must be numbers.") from None
    if not asked:
        raise Refused(RefusalCode.BAD_ARGUMENT, message="Give at least one position.")
    low, high = workspace.position_range
    used = [min(max(v, low), high) for v in asked]
    angles = angles if angles is not None else state.view_angles
    edge = picture_edge(workspace)
    drawn = [_region_picture(workspace, state, resolved, mm, edge, angles) for mm in used]
    shown, rest = split_shown(job, drawn)
    names = list(resolved.names)
    entries = save_pictures(
        job, workspace, "grep_atlas_view", shown, {"regions": names, "positions_mm": asked}
    )
    options = replace(
        default_options("template", atlas_channels=("template", "borders")), regions=resolved
    )
    absent: dict[str, list[str]] = {}
    for mm in used[: len(shown)]:
        present = regions_in_plane(workspace, state, mm, options, angles=angles)
        missing = [name for name in names if name not in present]
        if missing:
            absent[f"{mm:.2f}"] = missing
    return RegionsView(
        pictures=[picture.image for picture in shown],
        entries=entries,
        not_shown=not_shown(rest, "atlas"),
        regions=names,
        regions_not_in_plane=absent,
        clamped=[(a, u) for a, u in zip(asked, used, strict=True) if a != u],
    )
