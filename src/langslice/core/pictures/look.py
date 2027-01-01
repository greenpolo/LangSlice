"""``look``'s pictures: one request in, one :class:`Picture` out, drawn from the stack as it is."""

from __future__ import annotations

import contextvars
import logging
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.calibration import calibrate
from langslice.core.jsonable import to_jsonable
from langslice.core.pictures import sheet as sheets
from langslice.core.pictures.atlas_plane import atlas_caption, atlas_section, framed_atlas
from langslice.core.pictures.borders import atlas_um_per_px
from langslice.core.pictures.canvas import (
    OverlayFacts,
    PlacementLayers,
    compose_view,
    placement_layers,
)
from langslice.core.pictures.captions import angles_label, caption, view_angles_label
from langslice.core.pictures.frame import Frame, FrameModel, Recipe, Rendered, section_frame
from langslice.core.pictures.landmarks import Landmarks
from langslice.core.pictures.lines import zoom_box
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import (
    AtlasRequest,
    OverlayRequest,
    PlanesRequest,
    SectionRequest,
    atlas_channels,
    atlas_images_of,
    highlighted,
    section_look,
    shown_images,
    zoom_fractions,
)
from langslice.core.refusal import RefusedError
from langslice.core.sections import images as images_
from langslice.core.sections.channels import colour_words
from langslice.core.sections.native import framed_window
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_scale, render_slice
from langslice.core.stack.images import OpeningSource, RecipeSource, ScriptSource
from langslice.core.stack.landmarks import PairPlane
from langslice.core.stack.section import Angles, SectionRecord
from langslice.core.stack.stack import Stack, unknown_sections
from langslice.core.workspace import Workspace
from langslice.runtime.machine import GIB, free_memory_gib, io_threads

if TYPE_CHECKING:
    from langslice.core.pictures.requests import PictureRequest
    from langslice.core.sections.images import SectionLook
    from langslice.core.stack.record_store import RecordStore

RENDERER = "look"
FROM_FILE = " from the image file"
UNCALIBRATED = " (uncalibrated)"
LINEAR_MOVES = "the transform moves the section onto the atlas, which keeps its place"
ATLAS_UPSAMPLE = 4.0
"""How far past its own voxels an atlas zoom, or a section zoom past its working copy, is
enlarged."""
SECTION_FIELDS = (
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
Zoomed = AtlasRequest | SectionRequest | OverlayRequest


def snapshot(state: Stack, ids: Sequence[str]) -> dict[str, Any]:
    """The facts of *state* a picture of *ids* depends on (a render cache's key)."""
    sections: dict[str, Any] = {}
    for section_id in ids:
        section = state.by_id(section_id)
        if section is not None:
            row = section.to_json()
            sections[section_id] = {key: row[key] for key in SECTION_FIELDS}
    return to_jsonable({"sections": sections})


def framed_um_per_px(
    ws: Workspace, record: SectionRecord, working_um: float, *, long_edge: int
) -> float:
    """Micrometres per pixel of the render at *long_edge*; *working_um* the working copy's."""
    working = render_scale(ws, record.id, PREVIEW_LONG_EDGE)
    return float(working_um) * render_scale(ws, record.id, long_edge) / working


def _image_words(
    ws: Workspace, record: SectionRecord, names: Sequence[str], image: str
) -> tuple[str, str]:
    """``(short, full)``: what of the section is drawn, for a burned label and the caption."""
    if names:
        words = "raw " + colour_words(names)
        return words, f"{words}, each with automatic contrast"
    if images_.kind_of(ws, record, image) == images_.RAW:
        what = "raw channel, as the file holds it"
    else:
        entry = images_.entry_of(record, image)
        match images_.OPENING_SOURCE if entry is None else entry.source:
            case RecipeSource():
                what = "made from the channels by a stored recipe"
            case ScriptSource(note=note):
                what = f"made by a script: {note}"
            case OpeningSource() as opening:
                what = images_.opening_words(opening)
    return image, f"section image {image} ({what})"


def _orientation(record: SectionRecord) -> str:
    turns = [f"rotated {record.rotation_deg}"] if record.rotation_deg else []
    turns += ["flipped"] if record.flip else []
    return f" ({', '.join(turns)})" if turns else ""


def _where(record: SectionRecord) -> str:
    return f"at {record.position_mm:.2f} mm{angles_label(record.angles)}"


def _record(state: Stack, section: str) -> SectionRecord:
    record = state.by_id(section)
    if record is None:
        raise unknown_sections(state, [section])
    return record


def _zoom_pixels(window: Sequence[float] | None, base: Sequence[float]) -> tuple[float, ...]:
    if not window:
        return ()
    return (window[0] * base[0], window[1] * base[1], window[2] * base[0], window[3] * base[1])


def _zoom_extent(window: Sequence[float], base: Sequence[float]) -> float:
    """The long side, in pixels of the unzoomed picture, that *window* covers."""
    return max((window[2] - window[0]) * base[0], (window[3] - window[1]) * base[1], 1e-9)


def _zoom_tag(window: Sequence[float] | None, base: Sequence[float], shown: Sequence[float]) -> str:
    return f"zoom x{max(shown) / _zoom_extent(window, base):.1f}  " if window else ""


def _recipe(
    request: PictureRequest,
    shown: tuple[int, int],
    frame: Frame | None = None,
    record: SectionRecord | None = None,
    state: Stack | None = None,
) -> Recipe:
    """The saved recipe: the request as ``args``, the content size, the frame and, for a picture
    of a section, the atlas plane it was drawn at."""
    extra: dict[str, Any] = {}
    if frame is not None:
        extra["frames"] = (FrameModel.of(frame),)
    if record is not None and state is not None:
        extra["registration_context"] = {"plane": PairPlane.of(state, record).to_json()}
    args = request.model_dump(mode="json")
    return Recipe(renderer=RENDERER, args=args, shown=(shown[0], shown[1]), **extra)


def _section_rendered(
    ws: Workspace, record: SectionRecord, seen: SectionLook, request: SectionRequest
) -> tuple[Rendered, str, tuple[int, int]]:
    """The section drawn for *request*, the words on its enlarged pixels, and the size of the
    whole picture its zoom is a window of."""
    edge, window = request.edge, request.zoom
    whole = render_slice(ws, record, long_edge=edge, look=seen)
    base = whole.size
    if not window:
        return Rendered(whole, section_frame(record, base)), "", base
    picture: Rendered | None = None
    enlarged = ""
    try:
        picture, scale = framed_window(ws, record, seen, window, edge)
        enlarged = FROM_FILE + (f" (file pixels enlarged x{scale:.1f})" if scale > 1.05 else "")
    except IMAGE_FAILURES:
        logger.warning(
            "zoom of %s: the image file could not be read; drawn from its working copy",
            record.id,
            exc_info=True,
        )
    if picture is None:
        x0, y0, x1, y1 = cut = zoom_fractions(_zoom_pixels(window, base), base)
        larger_edge = math.ceil(edge / min(1.0, max(abs(x1 - x0), abs(y1 - y0), 1e-3)))
        larger = render_slice(ws, record, long_edge=larger_edge, look=seen)
        frame = section_frame(record, larger.size)
        box = zoom_box(cut, larger.size)
        picture = Rendered(larger, frame).cropped(larger.crop(box), box)
    if not enlarged and max(picture.size) < edge:
        factor = min(edge / max(picture.size), ATLAS_UPSAMPLE)
        if factor > 1.05:
            size = (round(picture.image.width * factor), round(picture.image.height * factor))
            picture = picture.cropped(picture.image.resize(size, Image.Resampling.LANCZOS))
            enlarged = f" (source pixels enlarged x{factor:.1f})"
    return picture, enlarged, base


def _section_picture(ws: Workspace, state: Stack, request: SectionRequest) -> tuple[Picture, float]:
    """The section picture and its micrometres per pixel."""
    record = _record(state, request.section)
    names, image = shown_images(ws, record, request.images)
    seen = section_look(ws, record, request.images)
    picture, enlarged, base = _section_rendered(ws, record, seen, request)
    edge, window = request.edge, request.zoom
    working = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    working_um, source = calibrate(state, ws, record, working)
    um = framed_um_per_px(ws, record, working_um, long_edge=edge)
    if window:
        um *= _zoom_extent(window, base) / max(picture.size)
    short, full = _image_words(ws, record, names, image)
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
        image=caption(drawn, label, min_width=edge if window else 0),
        caption=text,
        recipe=_recipe(request, picture.size, picture.frame, record, state),
        sections=(record.id,),
        mode="section",
        frame=picture.frame,
    )
    return shown, um


def overlay_layers(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    request: OverlayRequest,
    *,
    store: RecordStore | None = None,
) -> PlacementLayers:
    """The layers of *record*'s overlay before anything is burned; refused for an image, atlas
    layer or region the job does not have."""
    shown_images(ws, record, request.images)
    atlas_channels(ws, request.atlas_layers)
    highlighted(ws, request.highlight)
    return placement_layers(ws, state, record, request, store=store)[0]


def _deformation_words(facts: OverlayFacts, request: OverlayRequest, record: SectionRecord) -> str:
    match facts.deformation:
        case "drawn":
            return "deformation drawn: the section is warped onto the atlas, which keeps its place"
        case "not_drawable":
            return "deformation held but not drawable"
        case "none" if request.warp == "none" and record.deformation:
            return f"linear placement only: {LINEAR_MOVES}"
        case "none":
            return f"no deformation: {LINEAR_MOVES}"


def _overlay_picture(
    ws: Workspace,
    state: Stack,
    request: OverlayRequest,
    store: RecordStore | None,
    base: tuple[int, int] | None,
) -> Picture:
    record = _record(state, request.section)
    names, picked = shown_images(ws, record, request.images)
    channels = atlas_channels(ws, request.atlas_layers)
    regions = highlighted(ws, request.highlight)
    window = request.zoom
    if window and base is None:
        base = content_size(ws, state, request, store=store)
    zoom_px = _zoom_pixels(window, base) if base is not None else ()
    canvas, facts = placement_layers(ws, state, record, request, zoom_px=zoom_px, store=store)
    frame = canvas.frame
    atlas_words = " + ".join(channels) or "none"
    if atlas_images_of(ws, channels) and request.atlas_opacity > 0:
        atlas_words += f" (images at {request.atlas_opacity:g})"
    if canvas.border_word:
        atlas_words += f"; borders {canvas.border_word}"
    if regions:
        emphasis = "only" if request.highlight_only else "drawn thick, the other borders faint"
        atlas_words += f"; regions {', '.join(regions.names)} {emphasis}"
    text = (
        f"{record.id} overlay{_orientation(record)}, {_where(record)}; "
        f"{facts.transform_words or 'identity transform'}, "
        f"{_deformation_words(facts, request, record)}; "
        f"{canvas.um_per_px:.1f} um/px{UNCALIBRATED if facts.uncalibrated else ''}; "
        f"{_image_words(ws, record, names, picked)[1]}; atlas {atlas_words}"
        + (f";{FROM_FILE}" if canvas.from_file is not None else "")
    )
    image = compose_view(canvas)
    Landmarks(state, record, canvas.warp).paint(image, frame)
    return Picture(
        image=image,
        caption=text,
        recipe=_recipe(request, frame.size, frame, record, state),
        sections=(record.id,),
        mode="overlay",
        frame=frame,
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
    layers = overlay_layers(ws, state, _record(state, request.section), whole, store=store)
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


def _atlas_drawn(
    ws: Workspace, state: Stack, request: AtlasRequest, angles: Angles
) -> tuple[Rendered, float, tuple[int, int]]:
    """The atlas drawn for *request* at *angles*, its micrometres per pixel, and the size of the
    whole picture its zoom is a window of."""
    edge, window = request.edge, request.zoom
    voxel = atlas_um_per_px(ws.atlas)
    whole = framed_atlas(ws, state, request, angles)
    native = atlas_section(ws, state, request.position_mm, frame=True, angles=angles)
    base, base_um = whole.size, voxel * max(native.size) / max(whole.size)
    if window:
        um = max(base_um * _zoom_extent(window, base) / edge, voxel / ATLAS_UPSAMPLE)
        at_um = (base[0] * base_um / um, base[1] * base_um / um)
        zoom_px = _zoom_pixels(window, at_um)
        return framed_atlas(ws, state, request, angles, zoom_px=zoom_px, um_per_px=um), um, base
    wanted = max(base_um * max(whole.size) / edge, voxel / ATLAS_UPSAMPLE)
    if request.long_edge is not None and wanted < voxel * 0.99:
        picture = framed_atlas(ws, state, request, angles, um_per_px=wanted)
        return picture, wanted, picture.size
    return whole, base_um, base


def _atlas_picture(ws: Workspace, state: Stack, request: AtlasRequest) -> tuple[Picture, float]:
    """The atlas picture and its micrometres per pixel."""
    section = None if request.section is None else _record(state, request.section)
    angles: Angles = state.view_angles
    if section is not None:
        angles = section.angles
    elif request.cutting_angles is not None:
        angles = request.cutting_angles
    picture, um, base = _atlas_drawn(ws, state, request, angles)
    window = request.zoom
    median = section is None and request.cutting_angles is None and state.drawn_at_median(angles)
    label = _zoom_tag(window, base, picture.size) + atlas_caption(
        ws, state, request, angles, median=median
    )
    if section is not None:
        plane = f"{angles_label(angles)} ({section.id}'s cutting angles)"
    elif median:
        plane = view_angles_label(angles, median=True)
    elif request.cutting_angles is not None:
        plane = f"{angles_label(angles)} (the cutting angles asked for, not written)"
    else:
        plane = f"{angles_label(angles)} (the stack's cutting angles)"
    layers_words = " + ".join(atlas_channels(ws, request.atlas_layers)) or "none"
    text = (
        f"atlas at {request.position_mm:.2f} mm{plane}; {um:.1f} um/px; layers {layers_words}"
        + (f"; borders {picture.border_word}" if picture.border_word else "")
    )
    frame, drawn = picture.frame, picture.image
    if section is not None:
        frame = frame.of_section(section.id)
        drawn = drawn.copy()
        Landmarks(state, section).paint(drawn, frame)
    shown = Picture(
        image=caption(drawn, label),
        caption=text,
        recipe=_recipe(request, picture.size, frame if section else None, section, state),
        sections=(section.id,) if section else (),
        mode="atlas",
        frame=frame,
    )
    return shown, um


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
    edge = request.long_edge
    shown, shown_um = _section_picture(ws, state, SectionRequest(section=record.id, long_edge=edge))
    planes = [
        _atlas_picture(
            ws, state, AtlasRequest(position_mm=mm, cutting_angles=angles, long_edge=edge)
        )
        for mm in request.positions_mm
    ]
    um = min(plane_um for _plane, plane_um in planes)
    size = section_size(record)

    def scaled(image: Image.Image, image_um: float) -> Image.Image:
        factor = image_um / um
        wanted = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
        return image if wanted == image.size else image.resize(wanted, Image.Resampling.LANCZOS)

    tiles = [sheets.Tile(scaled(shown.image, shown_um * size), None, record.id)]
    tiles += [
        sheets.Tile(scaled(picture.image, plane_um), None, f"atlas {mm:.2f} mm")
        for (picture, plane_um), mm in zip(planes, request.positions_mm, strict=True)
    ]
    title = (
        f"{record.id} beside the atlas{angles_label(angles)}, one scale"
        f" (section at {size:.2f} of its physical size)"
    )
    return Picture(
        image=sheets.tile(tiles, request.edge, title=title).image,
        caption=title + ": " + ", ".join(f"{mm:.2f} mm" for mm in request.positions_mm),
        recipe=Recipe(renderer=RENDERER, args=request.model_dump(mode="json")),
        sections=(record.id,),
        mode="planes",
    )


def content_size(
    ws: Workspace, state: Stack, request: Zoomed, *, store: RecordStore | None = None
) -> tuple[int, int]:
    """The content size of *request*'s picture unzoomed: what a zoom box's pixels are read on."""
    whole = request.model_copy(update={"zoom": None})
    match whole:
        case SectionRequest():
            record = _record(state, whole.section)
            look = section_look(ws, record, whole.images)
            return render_slice(ws, record, long_edge=whole.edge, look=look).size
        case OverlayRequest():
            record = _record(state, whole.section)
            return overlay_layers(ws, state, record, whole, store=store).frame.size
        case AtlasRequest():
            frame = _atlas_picture(ws, state, whole)[0].frame
            return (0, 0) if frame is None else frame.size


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
            return _atlas_picture(ws, state, request)[0]
        case PlanesRequest():
            return _planes_picture(ws, state, request)


@dataclass(frozen=True)
class _Together:
    """How many pictures of one look are drawn at once on threads: as many as the machine's
    image threads and as fit in *free_share* of the free memory, a picture taking about
    *bytes_per_pixel* per pixel of a square of its long edge. Zooms are drawn in turn."""

    bytes_per_pixel: int = 128
    free_share: float = 0.25


TOGETHER = _Together()


def look_all(
    ws: Workspace,
    state: Stack,
    requests: Sequence[PictureRequest],
    *,
    store: RecordStore | None = None,
) -> list[Picture]:
    """The pictures of *requests* in order, several at once when they fit (the first drawn
    alone first, so what all read is read once); the first failure in order is raised."""

    def draw(request: PictureRequest) -> Picture:
        return look(ws, state, request, store=store)

    free_gib = free_memory_gib()
    zoomed = any(not isinstance(item, PlanesRequest) and item.zoom for item in requests)
    together = 1
    if len(requests) >= 2 and not zoomed and free_gib is not None:
        edge = max(item.edge for item in requests)
        fit = int(free_gib * GIB * TOGETHER.free_share) // (TOGETHER.bytes_per_pixel * edge * edge)
        together = max(1, min(len(requests) - 1, io_threads(), fit))
    if together < 2:
        return [draw(request) for request in requests]
    first = draw(requests[0])
    with ThreadPoolExecutor(together, thread_name_prefix="look") as pool:
        rest = [pool.submit(contextvars.copy_context().run, draw, item) for item in requests[1:]]
    return [first, *(future.result() for future in rest)]
