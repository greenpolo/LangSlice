"""``look``'s pictures: one request in, one :class:`Picture` out, drawn from the stack as it is."""

from __future__ import annotations

import contextvars
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.atlas.borders import atlas_um_per_px
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.calibration import calibrate
from langslice.core.geometry.landmarks import context as landmark_context
from langslice.core.jsonable import to_jsonable
from langslice.core.pictures import sheet as sheets
from langslice.core.pictures.atlas_plane import atlas_section
from langslice.core.pictures.canvas import PlacementLayers, compose_canvas, placement_layers
from langslice.core.pictures.captions import angles_label, caption, view_angles_label
from langslice.core.pictures.frame import Frame, Rendered
from langslice.core.pictures.landmarks import Landmarks
from langslice.core.pictures.options import Look
from langslice.core.pictures.panels import atlas_caption, framed_atlas, framed_section
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import (
    AtlasRequest,
    OverlayRequest,
    PlanesRequest,
    SectionRequest,
    ZoomedRequest,
)
from langslice.core.pictures.scale import framed_um_per_px
from langslice.core.pictures.sizes import picture_edge
from langslice.core.refusal import RefusedError
from langslice.core.sections import images as images_
from langslice.core.sections.channels import colour_words
from langslice.core.sections.native import framed_window
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice
from langslice.core.stack.images import OpeningSource, RecipeSource, ScriptSource
from langslice.core.stack.section import Angles, SectionRecord
from langslice.core.stack.stack import Stack, unknown_sections
from langslice.core.workspace import Workspace
from langslice.runtime.machine import GIB, free_memory_gib, io_threads

if TYPE_CHECKING:
    from langslice.core.pictures.requests import PictureRequest
    from langslice.core.stack.record_store import RecordStore

RENDERER = "look"
FROM_FILE = " from the image file"
UNCALIBRATED = " (uncalibrated)"
LINEAR_MOVES = "the transform moves the section onto the atlas, which keeps its place"
ATLAS_UPSAMPLE = 4.0
"""How far past its own voxels an atlas zoom, or a section zoom past its working copy, is
enlarged."""
SECTION_FIELDS: tuple[str, ...] = (
    "index_corrected",
    "position_mm",
    "cutting_angles_deg",
    "flip",
    "rotation_deg",
    "transform",
    "deformation",
    "damaged_regions",
    "landmarks",
    "images",
)

logger = logging.getLogger(__name__)


def snapshot(state: Stack, ids: Sequence[str], *, view_angles: bool = False) -> dict[str, Any]:
    """The facts of *state* a picture of *ids* depends on, plus *view_angles* for atlas pictures."""
    sections: dict[str, Any] = {}
    for section_id in ids:
        section = state.by_id(section_id)
        if section is not None:
            row = section.to_json()
            sections[section_id] = {key: row[key] for key in SECTION_FIELDS}
    data: dict[str, Any] = {"sections": sections}
    if view_angles:
        data["view_angles"] = list(state.view_angles)
    return to_jsonable(data)


def image_text(ws: Workspace, record: SectionRecord, name: str) -> str:
    """What section image *name* of *record* is, for a caption."""
    if images_.kind_of(ws, record, name) == images_.RAW:
        return "raw channel, as the file holds it"
    entry = images_.entry_of(record, name)
    match images_.OPENING_SOURCE if entry is None else entry.source:
        case RecipeSource():
            return "made from the channels by a stored recipe"
        case ScriptSource(note=note):
            return f"made by a script: {note}"
        case OpeningSource() as opening:
            return images_.opening_words(opening)


def image_words(
    ws: Workspace, record: SectionRecord, names: Sequence[str], image: str
) -> tuple[str, str]:
    """``(short, full)``: what of the section is drawn, for a burned label and the index caption."""
    if names:
        words = "raw " + colour_words(names)
        return words, f"{words}, each with automatic contrast"
    return image, f"section image {image} ({image_text(ws, record, image)})"


def _orientation(record: SectionRecord) -> str:
    turns = []
    if record.rotation_deg:
        turns.append(f"rotated {record.rotation_deg}")
    if record.flip:
        turns.append("flipped")
    return f" ({', '.join(turns)})" if turns else ""


def _where(record: SectionRecord) -> str:
    return f"at {record.position_mm:.2f} mm{angles_label(record.angles)}"


def _record(state: Stack, section: str) -> SectionRecord:
    record = state.by_id(section)
    if record is None:
        raise unknown_sections(state, [section])
    return record


def _zoom_pixels(window: Sequence[float] | None, base: tuple[float, float]) -> tuple[float, ...]:
    if not window:
        return ()
    return (window[0] * base[0], window[1] * base[1], window[2] * base[0], window[3] * base[1])


def _zoom_extent(window: Sequence[float], base: Sequence[float]) -> float:
    """The long side, in pixels of the unzoomed picture, that *window* covers."""
    return max((window[2] - window[0]) * base[0], (window[3] - window[1]) * base[1], 1e-9)


def _zoom_tag(window: Sequence[float] | None, base: Sequence[float], shown: Sequence[float]) -> str:
    if not window:
        return ""
    return f"zoom x{max(shown) / _zoom_extent(window, base):.1f}  "


def _recipe(
    request: PictureRequest,
    shown: tuple[int, int],
    frame: Frame | None = None,
    record: SectionRecord | None = None,
    state: Stack | None = None,
) -> dict[str, Any]:
    """The saved recipe: the request as ``args``, the content size, the frame and, for a picture
    of a section, the registration it was drawn under."""
    recipe: dict[str, Any] = {
        "renderer": RENDERER,
        "args": request.model_dump(mode="json"),
        "shown": [int(shown[0]), int(shown[1])],
    }
    if frame is not None:
        recipe["frames"] = [frame.to_json()]
    if record is not None and state is not None:
        recipe["registration_context"] = landmark_context(state, record)
    return recipe


def _section_picture(ws: Workspace, state: Stack, request: SectionRequest) -> tuple[Picture, float]:
    """The section picture and its micrometres per pixel."""
    record = _record(state, request.section)
    style = request.style()
    names, image = style.shown_images(ws, record)
    seen = style.section_look(ws, record)
    long_edge = style.edge(ws)
    window = request.zoom
    base = render_slice(ws, record, long_edge=long_edge, look=seen).size
    picture: Rendered | None = None
    enlarged = ""
    if window:
        try:
            picture, scale = framed_window(ws, record, seen, window, long_edge)
            enlarged = FROM_FILE + (f" (file pixels enlarged x{scale:.1f})" if scale > 1.05 else "")
        except IMAGE_FAILURES:
            logger.warning(
                "zoom of %s: the image file could not be read; drawn from its working copy",
                record.id,
                exc_info=True,
            )
    if picture is None:
        picture = framed_section(ws, record, seen, long_edge, _zoom_pixels(window, base))
    working = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    working_um, source = calibrate(state, ws, record, working)
    um = framed_um_per_px(ws, record, working_um, long_edge=long_edge)
    if window and not enlarged and max(picture.size) < long_edge:
        factor = min(long_edge / max(picture.size), ATLAS_UPSAMPLE)
        if factor > 1.05:
            picture = picture.cropped(
                picture.image.resize(
                    (round(picture.image.width * factor), round(picture.image.height * factor)),
                    Image.Resampling.LANCZOS,
                )
            )
            enlarged = f" (source pixels enlarged x{factor:.1f})"
    if window:
        um *= _zoom_extent(window, base) / max(picture.size)
    short, full = image_words(ws, record, names, image)
    label = (
        f"{_zoom_tag(window, base, picture.size)}{record.id}"
        f"{_orientation(record)}  [{short}]{enlarged}"
    )
    text = (
        f"{record.id} section{_orientation(record)}, "
        f"{_where(record)}; {um:.1f} um/px{UNCALIBRATED if source == 'uncalibrated' else ''}; "
        f"{full}" + (f";{FROM_FILE}" if enlarged.startswith(FROM_FILE) else "")
    )
    drawn = picture.image.copy()
    Landmarks(state, record).paint(drawn, picture.frame)
    shown = Picture(
        image=caption(drawn, label, min_width=long_edge if window else 0),
        caption=text,
        recipe=_recipe(request, picture.size, picture.frame, record, state),
        sections=(record.id,),
        mode="section",
        frame=picture.frame,
        um_per_px=um,
    )
    return shown, um


def overlay_layers(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    style: Look,
    *,
    store: RecordStore | None = None,
    zoom_px: tuple[float, ...] = (),
) -> PlacementLayers:
    """The layers of *record*'s ``overlay`` picture drawn in *style*, before anything is burned;
    refused for an image, atlas layer or region the job does not have."""
    style.shown_images(ws, record)
    style.atlas_channels(ws)
    style.regions(ws)
    layers, _row = placement_layers(
        ws, state, record, record.position_mm, style, zoom_px=zoom_px, store=store
    )
    return layers


def _deformation_words(drawn: object, request: OverlayRequest, record: SectionRecord) -> str:
    if drawn is True:
        return "deformation drawn: the section is warped onto the atlas, which keeps its place"
    if drawn is False:
        return "deformation held but not drawable"
    if request.warp == "none" and record.deformation:
        return f"linear placement only: {LINEAR_MOVES}"
    return f"no deformation: {LINEAR_MOVES}"


def _overlay_picture(
    ws: Workspace,
    state: Stack,
    request: OverlayRequest,
    store: RecordStore | None,
    base: tuple[int, int] | None,
) -> Picture:
    record = _record(state, request.section)
    style = request.style()
    names, picked = style.shown_images(ws, record)
    style.atlas_channels(ws)
    regions = style.regions(ws)
    window = request.zoom
    if window and base is None:
        base = content_size(ws, state, request, store=store)
    canvas, row = placement_layers(
        ws,
        state,
        record,
        record.position_mm,
        style,
        zoom_px=_zoom_pixels(window, base) if base is not None else (),
        store=store,
    )
    placed = compose_canvas(canvas, "overlay", **row)
    frame = canvas.frame
    um = canvas.um_per_px
    _short, full = image_words(ws, record, names, picked)
    atlas_words = " + ".join(style.atlas_channels(ws)) or "none"
    if style.atlas_picture_layers(ws) and style.opacity(ws) > 0:
        atlas_words += f" (images at {style.opacity(ws):g})"
    if canvas.border_word:
        atlas_words += f"; borders {canvas.border_word}"
    if regions:
        emphasis = "only" if request.highlight_only else "drawn thick, the other borders faint"
        atlas_words += f"; regions {', '.join(regions.names)} {emphasis}"
    calibration = row.get("calibration") or {}
    uncalibrated = UNCALIBRATED if calibration.get("source") == "uncalibrated" else ""
    text = (
        f"{record.id} overlay{_orientation(record)}, {_where(record)}; "
        f"{row.get('transform_words') or 'identity transform'}, "
        f"{_deformation_words(row.get('deformation_drawn'), request, record)}; "
        f"{um:.1f} um/px{uncalibrated}; {full}; atlas {atlas_words}"
        + (f";{FROM_FILE}" if canvas.from_file is not None else "")
    )
    image = placed.image
    Landmarks(state, record, canvas.warp).paint(image, frame)
    return Picture(
        image=image,
        caption=text,
        recipe=_recipe(request, frame.size, frame, record, state),
        sections=(record.id,),
        mode="overlay",
        um_per_px=um,
        frame=frame,
        parts=placed.parts,
        deformation=placed.deformation,
    )


def region_window(
    ws: Workspace,
    state: Stack,
    request: OverlayRequest,
    region: str,
    *,
    store: RecordStore | None = None,
) -> tuple[OverlayRequest, tuple[int, int]]:
    """*request* zoomed to *region*'s whole extent (5% margin) with only its lines drawn, and the
    unzoomed picture's content size; refused when the region is not on the overlay."""
    whole = request.model_copy(
        update={"zoom": None, "highlight": (region,), "highlight_only": True}
    )
    layers = overlay_layers(ws, state, _record(state, request.section), whole.style(), store=store)
    if not layers.highlighted_lines:
        raise RefusedError(f"Region {region!r} is absent from this overlay. Nothing was drawn.")
    geometry = layers.geometry
    points = np.concatenate(layers.highlighted_lines) * geometry.atlas_scale + np.asarray(
        geometry.atlas_offset
    )
    lower, upper = points.min(axis=0), points.max(axis=0)
    margin = np.maximum((upper - lower) * 0.05, 2 * geometry.atlas_scale)
    lower = np.maximum(0, (lower - margin) / np.asarray(geometry.size))
    upper = np.minimum(1, (upper + margin) / np.asarray(geometry.size))
    window = (float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1]))
    return whole.model_copy(update={"zoom": window}), layers.frame.size


def _atlas_angles(state: Stack, request: AtlasRequest) -> tuple[Angles, SectionRecord | None]:
    if request.section is not None:
        record = _record(state, request.section)
        return record.angles, record
    if request.cutting_angles is not None:
        return request.cutting_angles, None
    return state.view_angles, None


def _atlas_picture(ws: Workspace, state: Stack, request: AtlasRequest) -> Picture:
    angles, section = _atlas_angles(state, request)
    position_mm = request.position_mm
    style = request.style()
    long_edge = style.edge(ws)
    voxel = atlas_um_per_px(ws.atlas)
    whole = framed_atlas(ws, state, position_mm, style, long_edge=long_edge, angles=angles)
    native = atlas_section(ws, state, position_mm, frame=True, angles=angles)
    base, base_um = whole.size, voxel * max(native.size) / max(whole.size)
    window = request.zoom
    if window:
        um = max(base_um * _zoom_extent(window, base) / long_edge, voxel / ATLAS_UPSAMPLE)
        at_um = (base[0] * base_um / um, base[1] * base_um / um)
        picture = framed_atlas(
            ws,
            state,
            position_mm,
            style,
            long_edge=long_edge,
            zoom_px=_zoom_pixels(window, at_um),
            angles=angles,
            um_per_px=um,
        )
    else:
        picture, um = whole, base_um
        wanted = max(base_um * max(whole.size) / long_edge, voxel / ATLAS_UPSAMPLE)
        if request.long_edge is not None and wanted < voxel * 0.99:
            um = wanted
            picture = framed_atlas(
                ws, state, position_mm, style, long_edge=long_edge, angles=angles, um_per_px=um
            )
            base = picture.size
    median = section is None and request.cutting_angles is None and state.drawn_at_median(angles)
    label = _zoom_tag(window, base, picture.size) + atlas_caption(
        ws, state, position_mm, style, angles=angles, median=median
    )
    if section is not None:
        plane = f"{angles_label(angles)} ({section.id}'s cutting angles)"
    elif median:
        plane = view_angles_label(angles, median=True)
    elif request.cutting_angles is not None:
        plane = f"{angles_label(angles)} (the cutting angles asked for, not written)"
    else:
        plane = f"{angles_label(angles)} (the stack's cutting angles)"
    layers_words = " + ".join(style.atlas_channels(ws)) or "none"
    text = f"atlas at {position_mm:.2f} mm{plane}; {um:.1f} um/px; layers {layers_words}" + (
        f"; borders {picture.border_word}" if picture.border_word else ""
    )
    frame = picture.frame
    drawn = picture.image
    if section is not None:
        frame = frame.of_section(section.id)
        drawn = drawn.copy()
        Landmarks(state, section).paint(drawn, frame)
    return Picture(
        image=caption(drawn, label),
        caption=text,
        recipe=_recipe(request, picture.size, frame if section else None, section, state),
        sections=(section.id,) if section else (),
        mode="atlas",
        frame=frame,
        um_per_px=um,
        noted={"position_mm": float(position_mm)},
    )


def section_size(record: SectionRecord) -> float:
    """The section's registered size over its physical size (1 without a transform); a mirrored
    transform's negative scale counts by its size."""
    held = record.transform.physical if record.transform is not None else None
    across = None if held is None else held.scale_x
    down = None if held is None else held.scale_y
    if across is None or down is None or across == 0 or down == 0:
        return 1.0
    return float(np.sqrt(abs(float(across)) * abs(float(down))))


def _planes_picture(ws: Workspace, state: Stack, request: PlanesRequest) -> Picture:
    record = _record(state, request.section)
    angles = request.cutting_angles if request.cutting_angles is not None else record.angles
    shown, shown_um = _section_picture(
        ws, state, SectionRequest(section=record.id, long_edge=request.long_edge)
    )
    planes = [
        _atlas_picture(
            ws,
            state,
            AtlasRequest(position_mm=mm, cutting_angles=angles, long_edge=request.long_edge),
        )
        for mm in request.positions_mm
    ]
    um = min(picture.um_per_px for picture in planes)
    size = section_size(record)

    def scaled(image: Image.Image, image_um: float) -> Image.Image:
        factor = image_um / um
        wanted = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
        return image if wanted == image.size else image.resize(wanted, Image.Resampling.LANCZOS)

    tiles = [sheets.Tile(scaled(shown.image, shown_um * size), None, record.id)]
    tiles += [
        sheets.Tile(scaled(picture.image, picture.um_per_px), None, f"atlas {mm:.2f} mm")
        for picture, mm in zip(planes, request.positions_mm, strict=True)
    ]
    title = (
        f"{record.id} beside the atlas{angles_label(angles)}, one scale"
        f" (section at {size:.2f} of its physical size)"
    )
    tiled = sheets.tile(tiles, request.long_edge or picture_edge(ws), title=title)
    return Picture(
        image=tiled.image,
        caption=title + ": " + ", ".join(f"{mm:.2f} mm" for mm in request.positions_mm),
        recipe={"renderer": RENDERER, "args": request.model_dump(mode="json")},
        sections=(record.id,),
        mode="planes",
        um_per_px=um / tiled.scale,
    )


def content_size(
    ws: Workspace, state: Stack, request: ZoomedRequest, *, store: RecordStore | None = None
) -> tuple[int, int]:
    """The content size of *request*'s picture unzoomed: what a zoom box's pixels are read on."""
    whole = request.model_copy(update={"zoom": None})
    match whole:
        case SectionRequest():
            record = _record(state, whole.section)
            style = whole.style()
            return render_slice(
                ws, record, long_edge=style.edge(ws), look=style.section_look(ws, record)
            ).size
        case OverlayRequest():
            record = _record(state, whole.section)
            return overlay_layers(ws, state, record, whole.style(), store=store).frame.size
        case AtlasRequest():
            width, height = (_atlas_picture(ws, state, whole).recipe or {})["shown"]
            return int(width), int(height)


def look(
    ws: Workspace,
    state: Stack,
    request: PictureRequest,
    *,
    store: RecordStore | None = None,
    base: tuple[int, int] | None = None,
) -> Picture:
    """The picture of *request*, from *state* as it is. *store* gives an overlay its applied
    deformation; *base* is a zoomed overlay's unzoomed content size (None: measured first)."""
    match request:
        case SectionRequest():
            return _section_picture(ws, state, request)[0]
        case OverlayRequest():
            return _overlay_picture(ws, state, request, store, base)
        case AtlasRequest():
            return _atlas_picture(ws, state, request)
        case PlanesRequest():
            return _planes_picture(ws, state, request)


@dataclass(frozen=True)
class _Together:
    """How many pictures of one look are drawn at once, on threads.

    As many as the machine's threads for opening images, and as fit in *free_share* of the memory
    free when the look starts: a picture in the making holds about *bytes_per_pixel* for each
    pixel of a square of its long edge, most of it the borders' rasters at eight times the size.
    A zoom's pictures are drawn in turn, since one is drawn from a render as much larger as the
    zoom is deep. The first picture is drawn before the others, so what they all read (the atlas,
    its lookups) is read once.
    """

    bytes_per_pixel: int = 128
    free_share: float = 0.25


TOGETHER = _Together()


def _drawn_together(ws: Workspace, requests: Sequence[PictureRequest]) -> int:
    """How many of *requests* are drawn at once (:class:`_Together`)."""
    free_gib = free_memory_gib()
    zoomed = any(not isinstance(item, PlanesRequest) and item.zoom for item in requests)
    if len(requests) < 2 or zoomed or free_gib is None:
        return 1
    edge = max(item.long_edge or picture_edge(ws) for item in requests)
    each = TOGETHER.bytes_per_pixel * edge * edge
    return max(
        1, min(len(requests) - 1, io_threads(), int(free_gib * GIB * TOGETHER.free_share) // each)
    )


def _each(
    requests: Sequence[PictureRequest], draw: Callable[[PictureRequest], Picture], together: int
) -> list[Picture]:
    """*draw*'s picture of every request, in their order: in turn, or after the first *together*
    at once on threads. The first failure in the requests' order is the one raised either way."""
    if together < 2:
        return [draw(request) for request in requests]
    first = draw(requests[0])
    with ThreadPoolExecutor(together, thread_name_prefix="look") as pool:
        rest = [pool.submit(contextvars.copy_context().run, draw, item) for item in requests[1:]]
    return [first, *(future.result() for future in rest)]


def look_all(
    ws: Workspace,
    state: Stack,
    requests: Sequence[PictureRequest],
    *,
    store: RecordStore | None = None,
) -> list[Picture]:
    """The pictures of *requests*, in their order, several at once when they fit."""
    return _each(
        requests,
        lambda request: look(ws, state, request, store=store),
        _drawn_together(ws, requests),
    )


__all__ = [
    "RENDERER",
    "content_size",
    "image_words",
    "look",
    "look_all",
    "overlay_layers",
    "region_window",
    "section_size",
    "snapshot",
]
