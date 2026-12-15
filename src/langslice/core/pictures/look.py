"""``look``'s pictures, one :class:`Look` in, :class:`Picture` objects out.

Modes: ``section`` (each section alone, oriented, the whole image: a section
image, ``preprocessed`` by default, or several raw channels together),
``atlas`` (the plane at each position at the stack's view angles, or a
section's own plane), ``overlay`` (each section under its current
registration with the atlas borders, the applied deformation drawn unless
``warp`` is ``none``), ``positioning`` (the stack along its slicing axis,
ABBA's layout, in runs of positions) and ``planes`` (one section beside the
atlas at candidate positions, one scale). Defaults never read the job's
state, so one request draws the same kind of picture at every stage of a run.

Each picture's recipe, ``{"renderer": "look", "args", "state", "base",
"shown", "um_per_px"}``, holds the request, the facts of the stack it was
drawn from (:func:`snapshot`), the unzoomed and shown content sizes and the
micrometres per pixel shown; :func:`redraw` draws it again at a zoom window,
from the stack as it was when it has changed since.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image

from langslice.core.atlas.borders import atlas_um_per_px
from langslice.core.geometry.calibration import calibrate
from langslice.core.geometry.landmarks import Landmarks
from langslice.core.geometry.landmarks import context as landmark_context
from langslice.core.jsonable import JsonObject, to_jsonable
from langslice.core.pictures.atlas_plane import atlas_section
from langslice.core.pictures.canvas import (
    PlacementLayers,
    compose_canvas,
    placement_layers,
)
from langslice.core.pictures.captions import (
    angles_label,
    caption,
    view_angles_label,
)
from langslice.core.pictures.frame import Rendered
from langslice.core.pictures.layer import Layer, painted
from langslice.core.pictures.modes import LOOK_MODES
from langslice.core.pictures.options import (
    Look,
)
from langslice.core.pictures.panels import (
    atlas_caption,
    framed_atlas,
    framed_section,
)
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.positioning import (
    ATLAS_UPSAMPLE,
    POSITIONING_MAX_WIDTH,
    positioning_pictures,
)
from langslice.core.pictures.scale import framed_um_per_px
from langslice.core.pictures.section_layers import ScriptLayers
from langslice.core.pictures.sizes import picture_edge
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections import images as images_
from langslice.core.sections.channels import colour_words
from langslice.core.sections.native import framed_window
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice
from langslice.core.stack.section import Angles, Section
from langslice.core.stack.stack import Stack, unknown_sections
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.record_store import RecordStore

MODES: tuple[str, ...] = LOOK_MODES
RENDERER = "look"
WARP_CHOICES: tuple[str, ...] = ("applied", "none")
FROM_FILE = " from the image file"
SECTION_FIELDS: tuple[str, ...] = (
    "index_original",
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

UNCALIBRATED = " (uncalibrated)"


def snapshot(state: Stack, ids: Sequence[str], *, view_angles: bool = False) -> dict[str, Any]:
    """The facts of *state* a picture of *ids* depends on: each section's
    :data:`SECTION_FIELDS` (their section images included), and with
    *view_angles* the angles an atlas picture without a section is drawn at."""
    sections: dict[str, Any] = {}
    for section_id in ids:
        section = state.by_id(section_id)
        if section is not None:
            names = (*SECTION_FIELDS, "layers") if section.layers else SECTION_FIELDS
            sections[section_id] = section.fields_json(names)
    data: dict[str, Any] = {"sections": sections}
    if view_angles:
        data["view_angles"] = list(state.view_angles)
    return to_jsonable(data)


ANNOTATION_FIELDS: tuple[str, ...] = ("landmarks", "damaged_regions", "layers")


def _without_annotations(data: dict[str, Any]) -> dict[str, Any]:
    sections = {
        section_id: {k: v for k, v in fields.items() if k not in ANNOTATION_FIELDS}
        for section_id, fields in (data.get("sections") or {}).items()
    }
    return {**data, "sections": sections}


def differs_since(state: Stack, held: dict[str, Any]) -> bool:
    """Whether *state* differs from the snapshot *held* at all, landmark
    markers included: then an old picture is drawn from the restored snapshot."""
    ids = list((held.get("sections") or {}).keys())
    return snapshot(state, ids, view_angles="view_angles" in held) != to_jsonable(held)


REGISTRATION_FIELDS: tuple[str, ...] = ("flip", "rotation_deg", "transform", "deformation")


def changed_since(state: Stack, held: dict[str, Any], *, besides: Collection[str] = ()) -> bool:
    """Whether *state* differs from the snapshot *held* in anything the
    picture depends on (a section gone included). Landmark markers and
    damage marks are not part of it (:data:`ANNOTATION_FIELDS`): editing pairs
    or marking damage changes nothing a picture shows of the stack. The
    sections of *besides* were drawn under a registration they did not hold:
    their :data:`REGISTRATION_FIELDS` are not compared."""
    ids = list((held.get("sections") or {}).keys())
    now = _without_annotations(snapshot(state, ids, view_angles="view_angles" in held))
    then = _without_annotations(to_jsonable(held))
    for section_id in besides:
        for data in (now, then):
            fields = (data.get("sections") or {}).get(section_id)
            if isinstance(fields, dict):
                for name in REGISTRATION_FIELDS:
                    fields.pop(name, None)
    return now != then


class SectionGone(RefusedError):
    """``NOT_FOUND``: a section a picture showed is no longer in the stack."""

    def __init__(self, section_id: str) -> None:
        super().__init__(
            RefusalCode.NOT_FOUND,
            f"{section_id} is no longer in the stack, so this "
            "picture cannot be drawn again; draw the stack as "
            "it is now.",
        )


def restored(state: Stack, held: dict[str, Any]) -> Stack:
    """A copy of *state* with the snapshot *held* put back; *state* is
    untouched. :class:`SectionGone` when a section of the
    snapshot is no longer in the stack."""
    out = copy.deepcopy(state)
    snapshots = cast("dict[str, JsonObject]", held.get("sections") or {})
    for section_id in snapshots:
        if out.by_id(section_id) is None:
            raise SectionGone(section_id)
    for index, section in enumerate(out.slices):
        fields = snapshots.get(section.id)
        if fields is not None:
            out.slices[index] = section.with_fields({"layers": [], **fields})
    return out


def image_text(ws: Workspace, record: Section, name: str) -> str:
    """What section image *name* of *record* is, for a caption."""
    if images_.kind_of(ws, record, name) == images_.RAW:
        return "raw channel, as the file holds it"
    entry = images_.entry_of(record, name)
    source = None if entry is None else entry.source
    held: dict[str, Any] = dict(source or images_.opening_source(ws.settings))
    if "recipe" in held:
        return images_.recipe_words(held["recipe"])
    if "script" in held:
        return f"made by a script: {held['script']}"
    return f"{images_.opening_words(held)}, made when the job opened"


def image_words(
    ws: Workspace,
    record: Section,
    names: Sequence[str],
    image: str,
) -> tuple[str, str]:
    """``(short, full)``: what of the section is drawn, for a burned label and
    for the index caption: the section image and what it is, or the raw
    channels in their colours."""
    if names:
        words = "raw " + colour_words(names)
        return words, f"{words}, each with automatic contrast"
    return image, f"section image {image} ({image_text(ws, record, image)})"


def _orientation(record: Section) -> str:
    turns = []
    if record.rotation_deg:
        turns.append(f"rotated {record.rotation_deg}")
    if record.flip:
        turns.append("flipped")
    return f" ({', '.join(turns)})" if turns else ""


def _registration_words(request: Look, record: Section) -> str:
    """``, registration 3 (not held)``: the registration a picture draws the
    section under, when the request names one; empty otherwise."""
    named = request.registration_of(record.id)
    if named is None:
        return ""
    number, held = named
    return f", registration {number} ({'held' if held else 'not held'})"


def _where(record: Section) -> str:
    return f"at {record.position_mm:.2f} mm{angles_label(record.angles)}"


def _records(state: Stack, ids: Sequence[str]) -> list[Section]:
    if not ids:
        return sorted(state.slices, key=lambda record: record.index_original)
    records = [state.by_id(str(name)) for name in ids]
    unknown = [str(name) for name, record in zip(ids, records, strict=True) if record is None]
    if unknown:
        raise RefusedError(RefusalCode.NOT_FOUND, **unknown_sections(state, unknown))
    return [record for record in records if record is not None]


def _zoom_pixels(window: Sequence[float], base: tuple[float, float]) -> tuple[float, ...]:
    if not window:
        return ()
    return (window[0] * base[0], window[1] * base[1], window[2] * base[0], window[3] * base[1])


def _zoom_tag(window: Sequence[float], base: Sequence[float], shown: Sequence[float]) -> str:
    if not window:
        return ""
    extent = max((window[2] - window[0]) * base[0], (window[3] - window[1]) * base[1], 1e-9)
    return f"zoom x{max(shown) / extent:.1f}  "


def _recipe(
    request: Look,
    held: dict[str, Any],
    *,
    base: tuple[int, int],
    shown: tuple[int, int],
    um_per_px: float,
) -> dict[str, Any]:
    return {
        "renderer": RENDERER,
        "args": request.args(),
        "state": held,
        "base": [int(base[0]), int(base[1])],
        "shown": [int(shown[0]), int(shown[1])],
        "um_per_px": round(float(um_per_px), 4),
    }


def _marks(
    ws: Workspace,
    state: Stack,
    record: Section,
    request: Look,
    image: Image.Image,
    frame: Frame,
    warp: DeformableRecord | None = None,
) -> list[dict[str, Any]]:
    """*record*'s landmarks and the script layers *request* names painted on
    *image* through *frame*; the layers' notes."""
    layers: list[Layer] = [Landmarks(state, record, warp)]
    if request.layers:
        layers.append(ScriptLayers(state, record, request.layers, ws, warp))
    notes = painted(image, frame, layers)
    return notes[1] if request.layers else []


def _section_picture(
    ws: Workspace,
    state: Stack,
    record: Section,
    request: Look,
    long_edge: int,
    base: tuple[int, int] | None,
) -> Picture:
    names, image = request.shown_images(ws, record)
    look_ = request.section_look(ws, record)
    whole = render_slice(ws, record, long_edge=long_edge, look=look_)
    base = base or whole.size
    picture: Rendered | None = None
    enlarged = ""
    if request.zoom:
        try:
            picture, scale = framed_window(ws, record, look_, tuple(request.zoom), long_edge)
            enlarged = FROM_FILE + (f" (file pixels enlarged x{scale:.1f})" if scale > 1.05 else "")
        except Exception:
            logger.warning(
                "zoom of %s: the image file could not be read; drawn from its working copy",
                record.id,
                exc_info=True,
            )
    if picture is None:
        picture = framed_section(
            ws, record, look_, long_edge, _zoom_pixels(request.zoom, base) if request.zoom else ()
        )
    working = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    working_um, source = calibrate(state, ws, record, working)
    base_um = framed_um_per_px(ws, record, working_um, long_edge=long_edge, look=look_)
    if request.zoom and not enlarged and max(picture.size) < long_edge:
        factor = min(long_edge / max(picture.size), ATLAS_UPSAMPLE)
        if factor > 1.05:
            picture = picture.cropped(
                picture.image.resize(
                    (round(picture.image.width * factor), round(picture.image.height * factor)),
                    Image.Resampling.LANCZOS,
                )
            )
            enlarged = f" (source pixels enlarged x{factor:.1f})"
    um = base_um * (
        max(
            (request.zoom[2] - request.zoom[0]) * base[0],
            (request.zoom[3] - request.zoom[1]) * base[1],
        )
        / max(picture.size)
        if request.zoom
        else 1.0
    )
    short, full = image_words(ws, record, names, image)
    registration = _registration_words(request, record)
    label = (
        f"{_zoom_tag(request.zoom, base, picture.size)}{record.id}"
        f"{_orientation(record)}{registration}  [{short}]{enlarged}"
    )
    text = (
        f"{record.id} section{_orientation(record)}{registration}, "
        f"{_where(record)}; {um:.1f} um/px{UNCALIBRATED if source == 'uncalibrated' else ''}; "
        f"{full}" + (f";{FROM_FILE}" if enlarged.startswith(FROM_FILE) else "")
    )
    drawn = picture.image.copy()
    drawn_layers = _marks(ws, state, record, request, drawn, picture.frame)
    image = caption(drawn, label, min_width=long_edge if request.zoom else 0)
    held = snapshot(state, [record.id])
    one = replace(request, sections=(record.id,))
    recipe = _recipe(one, held, base=base, shown=picture.size, um_per_px=um)
    recipe["frames"] = [picture.frame.to_json()]
    recipe["registration_context"] = landmark_context(state, record)
    return Picture(
        image=image,
        caption=text,
        recipe=recipe,
        sections=(record.id,),
        mode="section",
        frame=picture.frame,
        um_per_px=um,
        facts={
            **({"layers": drawn_layers} if drawn_layers else {}),
        },
    )


def overlay_layers(
    ws: Workspace,
    state: Stack,
    record: Section,
    request: Look,
    *,
    store: RecordStore | None = None,
) -> PlacementLayers:
    """The layers of *record*'s ``overlay`` picture under *request*, before
    anything is burned into them: the section on the canvas, the atlas
    borders' coverage, the frame and the scale bar's place
    (:func:`langslice.core.pictures.canvas.placement_layers`), from the
    options :func:`look` draws the same overlay with (its images, atlas
    layers, highlighted regions, warp and long edge; no zoom)."""
    request.shown_images(ws, record)
    request.atlas_channels(ws)
    request.regions(ws)
    layers, _row = placement_layers(
        ws,
        state,
        record,
        record.position_mm,
        request,
        store=store,
        label_note=_registration_words(request, record),
    )
    return layers


def atlas_image(ws: Workspace, state: Stack, position_mm: float, long_edge: int) -> Image.Image:
    """The atlas plane at *position_mm* as :func:`look`'s ``atlas`` picture
    draws it, without its caption: the default atlas layers at the stack's
    view angles, framed to its anatomy, at most *long_edge* and never
    enlarged past the plane's own voxels."""
    request = Look(mode="atlas", positions_mm=(position_mm,), long_edge=long_edge)
    return framed_atlas(
        ws, state, position_mm, request, long_edge=long_edge, angles=state.view_angles
    ).image


def _overlay_picture(
    ws: Workspace,
    state: Stack,
    record: Section,
    request: Look,
    long_edge: int,
    base: tuple[int, int] | None,
    store: RecordStore | None,
) -> Picture:
    names, picked = request.shown_images(ws, record)
    layers = request.atlas_channels(ws)
    regions = request.regions(ws)
    position = record.position_mm
    if request.zoom and base is None:
        whole, _row = placement_layers(ws, state, record, position, request, store=store)
        base = whole.frame.size
    canvas, row = placement_layers(
        ws,
        state,
        record,
        position,
        request,
        zoom_px=_zoom_pixels(request.zoom, base) if request.zoom and base is not None else (),
        store=store,
        label_note=_registration_words(request, record),
    )
    placed = compose_canvas(canvas, "overlay", **row)
    image = placed.image
    frame = canvas.frame
    shown = frame.size
    um = canvas.um_per_px
    base = base or shown
    short, full = image_words(ws, record, names, picked)
    drawn = placed.facts.get("deformation_drawn")
    warp_words = (
        "deformation drawn: the section is warped onto the atlas, which keeps its place"
        if drawn
        else "deformation held but not drawable"
        if drawn is False
        else f"linear placement only: {LINEAR_MOVES}"
        if request.warp == "none" and record.deformation
        else f"no deformation: {LINEAR_MOVES}"
    )
    atlas_words = " + ".join(layers) or "none"
    if request.atlas_picture_layers(ws) and request.opacity(ws) > 0:
        atlas_words += f" (images at {request.opacity(ws):g})"
    if canvas.border_word:
        atlas_words += f"; borders {canvas.border_word}"
    if regions:
        emphasis = "only" if request.region_only else "drawn thick, the other borders faint"
        atlas_words += f"; regions {', '.join(regions.names)} {emphasis}"
    read = canvas.from_file
    calibration = placed.facts.get("calibration") or {}
    uncalibrated = UNCALIBRATED if calibration.get("source") == "uncalibrated" else ""
    text = (
        f"{record.id} overlay{_orientation(record)}{_registration_words(request, record)}, "
        f"{_where(record)}; "
        f"{placed.facts.get('transform_words') or 'identity transform'}, "
        f"{warp_words}; {um:.1f} um/px{uncalibrated}; {full}; atlas {atlas_words}"
        + (f";{FROM_FILE}" if read is not None else "")
    )
    held = snapshot(state, [record.id])
    one = replace(request, sections=(record.id,))
    recipe = _recipe(one, held, base=base, shown=shown, um_per_px=um)
    drawn_layers = _marks(ws, state, record, request, image, frame, canvas.warp)
    recipe["frames"] = [frame.to_json()]
    recipe["registration_context"] = landmark_context(state, record)
    return Picture(
        image=image,
        caption=text,
        recipe=recipe,
        sections=(record.id,),
        mode="overlay",
        um_per_px=um,
        facts={
            **placed.facts,
            **({"layers": drawn_layers} if drawn_layers else {}),
        },
        frame=frame,
        parts=placed.parts,
        deformation=placed.deformation,
    )


def overlay_region_window(
    ws: Workspace,
    state: Stack,
    recipe: dict[str, Any],
    region: str,
    *,
    store: RecordStore | None = None,
) -> tuple[dict[str, Any], tuple[float, ...]]:
    """A single region's bounds on the saved overlay's full canvas.

    Use its snapshot and the renderer's side-aware contours, including the
    registration's mirror, rather than a box measured on today's placement.
    The margin is 5% of the region's extent on each axis.
    """
    request = Look.from_args(recipe["args"])
    request = replace(request, zoom=(), highlight=(region,), region_only=True)
    held = recipe.get("state") or {}
    drawn = restored(state, held) if held else state
    records = _records(drawn, request.sections)
    if len(records) != 1:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "region needs an overlay picture of one section; "
            "draw that section's overlay alone and give its "
            "picture.",
        )
    layers = overlay_layers(ws, drawn, records[0], request, store=store)
    if not layers.highlighted_lines:
        raise RefusedError(RefusalCode.NOT_FOUND, f"Region {region!r} is absent from this overlay.")
    points = np.concatenate(layers.highlighted_lines)
    geometry = layers.geometry
    points = points * geometry.atlas_scale + np.asarray(geometry.atlas_offset)
    lower, upper = points.min(axis=0), points.max(axis=0)
    margin = np.maximum((upper - lower) * 0.05, 2 * geometry.atlas_scale)
    lower = np.maximum(0, (lower - margin) / np.asarray(geometry.size))
    upper = np.minimum(1, (upper + margin) / np.asarray(geometry.size))
    window = (float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1]))
    return {**recipe, "args": request.args()}, window


LINEAR_MOVES = "the transform moves the section onto the atlas, which keeps its place"


def _atlas_picture(
    ws: Workspace,
    state: Stack,
    position_mm: float,
    request: Look,
    long_edge: int,
    base: tuple[int, int] | None,
    base_um: float | None,
    angles: Angles,
) -> Picture:
    layers = request.atlas_channels(ws)
    voxel = atlas_um_per_px(ws.atlas)
    measured = base is None or base_um is None
    whole = None
    if base is None or base_um is None:
        whole = framed_atlas(ws, state, position_mm, request, long_edge=long_edge, angles=angles)
        native = atlas_section(ws, state, position_mm, frame=True, angles=angles)
        base, base_um = whole.size, voxel * max(native.size) / max(whole.size)
    if request.zoom:
        extent = max(
            (request.zoom[2] - request.zoom[0]) * base[0],
            (request.zoom[3] - request.zoom[1]) * base[1],
        )
        um = max(base_um * extent / long_edge, voxel / ATLAS_UPSAMPLE)
        at_um = (base[0] * base_um / um, base[1] * base_um / um)
        picture = framed_atlas(
            ws,
            state,
            position_mm,
            request,
            long_edge=long_edge,
            zoom_px=_zoom_pixels(request.zoom, at_um),
            angles=angles,
            um_per_px=um,
        )
    else:
        picture = (
            whole
            if whole is not None
            else framed_atlas(ws, state, position_mm, request, long_edge=long_edge, angles=angles)
        )
        um = base_um
        if request.long_edge:
            wanted = (
                max(base_um * max(picture.size) / int(request.long_edge), voxel / ATLAS_UPSAMPLE)
                if measured
                else base_um
            )
            if wanted < voxel * 0.99:
                um = wanted
                picture = framed_atlas(
                    ws,
                    state,
                    position_mm,
                    request,
                    long_edge=long_edge,
                    angles=angles,
                    um_per_px=um,
                )
                base = picture.size
    section = state.by_id(request.sections[0]) if len(request.sections) == 1 else None
    median = (
        state.drawn_at_median(angles)
        if section is None and request.cutting_angles is None
        else False
    )
    label = _zoom_tag(request.zoom, base, picture.size) + atlas_caption(
        ws, state, position_mm, request, angles=angles, median=median
    )
    layers_words = " + ".join(layers) or "none"
    plane = (
        view_angles_label(angles, median=True)
        if median
        else f"{angles_label(angles)} (the cutting angles asked for, not written)"
        if request.cutting_angles is not None
        else f"{angles_label(angles)} (the stack's cutting angles)"
    )
    if section:
        plane = f"{angles_label(angles)} ({section.id}'s cutting angles)"
    text = f"atlas at {position_mm:.2f} mm{plane}; {um:.1f} um/px; layers {layers_words}" + (
        f"; borders {picture.border_word}" if picture.border_word else ""
    )
    frame = picture.frame
    if section is not None:
        frame = frame.of_section(section.id)
        drawn = picture.image.copy()
        Landmarks(state, section).paint(drawn, frame)
    else:
        drawn = picture.image
    image = caption(drawn, label)
    held = snapshot(state, [section.id] if section else [], view_angles=True)
    one = replace(request, positions_mm=(float(position_mm),))
    recipe = _recipe(one, held, base=base, shown=picture.size, um_per_px=um)
    if section:
        recipe["frames"] = [frame.to_json()]
        recipe["registration_context"] = landmark_context(state, section)
    return Picture(
        image=image,
        caption=text,
        recipe=recipe,
        sections=(section.id,) if section else (),
        mode="atlas",
        frame=frame,
        um_per_px=um,
        facts={"position_mm": float(position_mm)},
        noted={"position_mm": float(position_mm)},
    )


def _positioning(
    ws: Workspace,
    state: Stack,
    request: Look,
    long_edge: int,
    angles: Angles,
    zoom_edge: int | None,
) -> list[Picture]:
    records = _records(state, request.sections)
    request.atlas_channels(ws)
    shown_words: dict[str, str] = {}

    def look_of(record: Section) -> Any:
        names, image = request.shown_images(ws, record)
        shown_words.setdefault(record.id, image_words(ws, record, names, image)[0])
        return request.section_look(ws, record)

    for record in records:
        look_of(record)
    words = sorted(set(shown_words.values()))
    try:
        drawn = positioning_pictures(
            ws,
            state,
            records,
            [float(v) for v in request.positions_mm],
            look_of=look_of,
            atlas_look=request,
            angles=angles,
            tile_edge=long_edge,
            max_width=POSITIONING_MAX_WIDTH,
            part=request.part,
            window=request.zoom,
            zoom_edge=zoom_edge,
            shown=words[0] if len(words) == 1 else "",
        )
    except IndexError as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message=str(exc)) from None
    held = snapshot(state, [record.id for record in records], view_angles=True)
    whole = replace(request, sections=tuple(r.id for r in records))
    out: list[Picture] = []
    for one in drawn:
        layout = one.layout
        ids = tuple(slot.key for slot in layout.sections)
        rows = ", ".join(f"{slot.label[0]} {slot.position_mm:.2f} mm" for slot in layout.sections)
        text = one.caption + (f". Sections: {rows}" if rows else "")
        counts = [
            f"{section.id}: {len(section.landmarks.pairs)}"
            for section in records
            if section.id in ids and section.landmarks and section.landmarks.pairs
        ]
        if counts:
            counts_text = "landmarks " + ", ".join(counts)
            text += f"; {counts_text}"
        recipe = _recipe(
            replace(whole, part=layout.part),
            held,
            base=(layout.width, layout.height),
            shown=one.content,
            um_per_px=one.um_per_px,
        )
        extra = {
            "part": layout.part,
            "parts": layout.parts,
            "positions_mm": [slot.position_mm for slot in layout.atlas],
            "range_mm": [float(v) for v in layout.range_mm],
        }
        out.append(
            Picture(
                image=one.image,
                caption=text,
                recipe=recipe,
                sections=ids,
                mode="positioning",
                um_per_px=one.um_per_px,
                facts=extra,
                noted=extra,
            )
        )
    return out


def look(
    ws: Workspace,
    state: Stack,
    request: Look,
    *,
    store: RecordStore | None = None,
    angles: Angles | None = None,
    base: tuple[int, int] | None = None,
    base_um: float | None = None,
    zoom_edge: int | None = None,
) -> list[Picture]:
    """The pictures of *request*: one per section (``section``,
    ``overlay``), one per position (``atlas``), one per run of positions
    (``positioning``: one for a short stack; with ``part``, that one).

    *store* (a :class:`~langslice.core.stack.record_store.RecordStore`) gives an
    overlay its applied deformation. *angles* is the plane an atlas picture
    without a section is drawn at (None: ``Stack.view_angles``). *base* /
    *base_um* are the unzoomed picture's content size and scale when the
    request zooms (:func:`redraw` passes the recipe's); without them the
    unzoomed picture is measured first. *zoom_edge* is a positioning zoom's
    long edge (None: the unzoomed picture's).
    """
    if request.mode not in MODES:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"mode must be one of {', '.join(MODES)}")
    if request.warp not in WARP_CHOICES:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"warp must be one of {', '.join(WARP_CHOICES)}"
        )
    long_edge = int(request.long_edge or picture_edge(ws))
    if request.cutting_angles is not None and request.mode not in ("atlas", "planes"):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "cutting_angles draws atlas or planes mode at positions_mm; a section's picture "
            "is at its own plane. Nothing was drawn.",
        )
    if request.mode == "atlas" and request.cutting_angles is not None and request.sections:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "cutting_angles draws atlas mode at positions_mm, not a section's own plane; "
            "planes mode draws a section beside the atlas at positions and angles. "
            "Nothing was drawn.",
        )
    plane = (
        request.cutting_angles
        if request.cutting_angles is not None
        else angles
        if angles is not None
        else state.view_angles
    )
    if request.mode == "positioning":
        return _positioning(ws, state, request, long_edge, plane, zoom_edge)
    if request.mode == "planes":
        return [_planes_picture(ws, state, request, long_edge)]
    if request.mode == "atlas":
        if request.sections:
            records = _records(state, request.sections)
            own = tuple(record.position_mm for record in records)
            if request.positions_mm and tuple(request.positions_mm) != own:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "Name sections or give positions_mm, not both: a "
                    "section's atlas picture is at its own plane.",
                )
            return [
                _atlas_picture(
                    ws,
                    state,
                    record.position_mm,
                    replace(request, sections=(record.id,), positions_mm=(record.position_mm,)),
                    long_edge,
                    base,
                    base_um,
                    record.angles,
                )
                for record in records
            ]
        if not request.positions_mm:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "atlas mode needs positions_mm or sections; nothing was drawn.",
            )
        return [
            _atlas_picture(ws, state, float(mm), request, long_edge, base, base_um, plane)
            for mm in request.positions_mm
        ]
    records = _records(state, request.sections)
    if request.mode == "section":
        return [_section_picture(ws, state, record, request, long_edge, base) for record in records]
    return [
        _overlay_picture(ws, state, record, request, long_edge, base, store) for record in records
    ]


MAX_PLANES = 15
"""The ``planes`` picture: one section beside the atlas at up to this many
candidate positions, every tile at one scale (the atlas's micrometres per
pixel, the section at its registered size)."""


def section_size(record: Section) -> float:
    """The section's registered size over its physical size: the geometric
    mean of its transform's two scales, 1 without a transform that says."""
    held = record.transform.physical if record.transform is not None else None
    across = None if held is None else held.scale_x
    down = None if held is None else held.scale_y
    if across is None or down is None or across <= 0 or down <= 0:
        return 1.0
    return float(np.sqrt(float(across) * float(down)))


def _planes_picture(ws: Workspace, state: Stack, request: Look, long_edge: int) -> Picture:
    from langslice.core.pictures import sheet as sheets

    records = _records(state, request.sections)
    if len(records) != 1:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "planes mode draws one section; name one.")
    if not request.positions_mm or len(request.positions_mm) > MAX_PLANES:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"planes mode needs 1 to {MAX_PLANES} positions_mm; nothing was drawn.",
        )
    record = records[0]
    angles = request.cutting_angles if request.cutting_angles is not None else record.angles
    shown = _section_picture(
        ws, state, record, replace(request, mode="section", cutting_angles=None), long_edge, None
    )
    atlas_request = replace(request, mode="atlas", sections=(), registrations=())
    planes = [
        _atlas_picture(ws, state, float(mm), atlas_request, long_edge, None, None, angles)
        for mm in request.positions_mm
    ]
    um = min(picture.um_per_px for picture in planes)
    size = section_size(record)

    def scaled(image: Image.Image, image_um: float) -> Image.Image:
        factor = image_um / um
        wanted = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
        return image if wanted == image.size else image.resize(wanted, Image.Resampling.LANCZOS)

    tiles = [sheets.Tile(scaled(shown.image, shown.um_per_px * size), None, record.id)]
    tiles += [
        sheets.Tile(scaled(picture.image, picture.um_per_px), None, f"atlas {float(mm):.2f} mm")
        for picture, mm in zip(planes, request.positions_mm, strict=True)
    ]
    title = (
        f"{record.id} beside the atlas{angles_label(angles)}, one scale"
        f" (section at {size:.2f} of its physical size)"
    )
    tiled = sheets.tile(tiles, long_edge, title=title)
    return Picture(
        image=tiled.image,
        caption=title + ": " + ", ".join(f"{float(mm):.2f} mm" for mm in request.positions_mm),
        recipe={},
        sections=(record.id,),
        mode="planes",
        um_per_px=um / tiled.scale,
    )


def redraw(
    recipe: dict[str, Any],
    window: Sequence[float],
    ws: Workspace,
    state: Stack,
    *,
    store: RecordStore | None = None,
    zoom_edge: int | None = None,
) -> Picture:
    """The picture of *recipe* drawn again at *window* (fractions of its
    unzoomed content; empty: whole), from the stack as it was when the
    recipe was made (``stale`` when it has changed since).
    :class:`SectionGone` when a section it showed is gone.
    """
    request = replace(Look.from_args(recipe["args"]), zoom=tuple(float(v) for v in window))
    held = recipe.get("state") or {}
    named = {name for name, _number, was_held in request.registrations if not was_held}
    stale = bool(held) and changed_since(state, held, besides=named)
    drawn = restored(state, held) if bool(held) and differs_since(state, held) else state
    for section_id in request.sections:
        if drawn.by_id(section_id) is None:
            raise SectionGone(section_id)
    angles = held.get("view_angles")
    base = recipe.get("base")
    pictures = look(
        ws,
        drawn,
        request,
        store=store,
        angles=(float(angles[0]), float(angles[1])) if angles else None,
        base=(int(base[0]), int(base[1])) if base else None,
        base_um=_base_um(recipe),
        zoom_edge=zoom_edge,
    )
    return replace(pictures[0], stale=stale)


def _base_um(recipe: dict[str, Any]) -> float | None:
    """The unzoomed picture's micrometres per pixel, from a recipe drawn at
    any window."""
    um = recipe.get("um_per_px")
    window = (recipe.get("args") or {}).get("zoom") or []
    base, shown = recipe.get("base"), recipe.get("shown")
    if um is None or not base or not shown:
        return None
    if not window:
        return float(um)
    extent = max((window[2] - window[0]) * base[0], (window[3] - window[1]) * base[1])
    return float(um) * max(shown) / max(extent, 1e-9)


__all__ = [
    "Look",
    "MODES",
    "RENDERER",
    "atlas_image",
    "changed_since",
    "differs_since",
    "image_words",
    "look",
    "overlay_layers",
    "redraw",
    "restored",
    "snapshot",
]
