"""A section on its physical canvas at a placement: every placement picture.

The core of ``look``'s ``overlay`` pictures (and so of every change tool's
picture of what it wrote) and of ``mark_damage``'s. Plain inputs in (the
workspace, the stack state, a section record, numbers, the call's
:class:`~langslice.core.pictures.options.DisplayOptions`), plain PIL pictures
with their captions burned in out, plus the metadata a door words its reply
from. No undo, no gates, no message types.

- :func:`canvas_layers` — the ONE builder of a section at a placement on its
  millimetre-true canvas
  (:func:`langslice.core.pictures.canvas.physical_layers`), drawn from the
  render the options ask for at the call's picture size. It returns the
  :class:`CanvasLayers`: the :class:`~langslice.core.pictures.canvas.PlacementLayers`
  (the section alone, the atlas borders' coverage, the scale bar) and the
  :class:`CanvasFrame` they were drawn in (everything that fixes the canvas,
  kept so the job folder can later be given the picture's layers without
  re-deriving the geometry). :func:`compose_canvas` finishes them into the
  captioned picture (:class:`Canvas`) and :func:`draw_canvas` does both.
- :func:`stored_placement` — a section's stored in-plane transform as a
  drawable map; :func:`current_warp` — its applied deformation, when it
  still sits on its placement.
- :func:`placement_layers` / :func:`placement_pictures` — one section at one
  position on the physical canvas, under its complete current registration,
  as layers and as the finished picture.
- :func:`stage` / :class:`Staged` — the interactive transform's section, its
  calibrated canvas and the resolved pivot.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.atlas.planes import PlaneCut
from langslice.core.fits.affine import calibrate
from langslice.core.fits.deformable.record import DeformableRecord
from langslice.core.geometry.affine import (
    denormalized_affine,
    physical_affine_matrix,
)
from langslice.core.pictures.canvas import (
    CanvasGeometry,
    PanelFrame,
    PlacementLayers,
    SectionDetail,
    canvas_geometry,
    compose_view,
    knob_words,
    physical_layers,
    pivot_on_canvas,
    unzoomed_content_size,
)
from langslice.core.pictures.drawn import PictureNote
from langslice.core.pictures.options import MODE_RULES, DisplayOptions
from langslice.core.pictures.panels import atlas_image_picture
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.sections.images import Look
from langslice.core.sections.renders import (
    PREVIEW_LONG_EDGE,
    render_slice,
    rescale_section_matrix,
    shown_section,
)
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.fits.deformation import RecordStore


logger = logging.getLogger(__name__)

IDENTITY_KNOBS: dict[str, float] = {
    "rotation_deg": 0.0,
    "scale_x": 1.0,
    "scale_y": 1.0,
    "translate_x_mm": 0.0,
    "translate_y_mm": 0.0,
}
WARPED_PLACEMENT_MODES = ("overlay", "section")


@dataclass(frozen=True)
class CanvasFrame:
    """Everything one physical picture's canvas is drawn from.

    The canvas itself is :func:`langslice.core.pictures.canvas.canvas_geometry`
    of (``section.size``, ``um_per_px``, the atlas and ``cut``, the plane it is
    cut at); the section sits on it under ``params`` (the
    knobs about ``pivot`` / ``pivot_in_section``, or a ready 2x3 on
    ``section``'s frame), then ``warp`` (an applied deformation record)
    resamples it; ``deformation`` is the folder (relative to the job folder)
    of the section's applied record when ``warp`` is drawn; ``zoom`` crops
    the canvas and ``long_edge`` sizes the panel.
    Holding these, the section as placed, the atlas labels, the border mask and
    the pixel-to-atlas map can all be drawn in the same frame as the picture.
    """

    section_id: str
    section: Image.Image
    um_per_px: float
    cut: PlaneCut
    params: dict[str, float] | np.ndarray
    pivot: tuple[float, float] | None
    pivot_in_section: tuple[float, float] | None
    warp: DeformableRecord | None
    zoom: list[float] | None
    long_edge: int
    deformation: str | None = None


@dataclass(frozen=True)
class CanvasLayers:
    """One placement's *layers* (:class:`PlacementLayers`) and the *frame*
    they were drawn in."""

    layers: PlacementLayers
    frame: CanvasFrame


@dataclass(frozen=True)
class Canvas:
    """One placement's finished picture (captioned), the frame it was drawn
    in, and where its pixels sit
    (:class:`~langslice.core.pictures.canvas.PanelFrame`: what
    :mod:`langslice.core.pictures.layers` computes the layers from)."""

    image: Image.Image
    frame: CanvasFrame
    panel: PanelFrame

    @property
    def note(self) -> PictureNote:
        """What the picture shows, as the job's picture store saves it."""
        return PictureNote(
            sections=(self.frame.section_id,),
            mode=self.panel.mode,
            frame=self.frame,
            panel=self.panel,
            deformation=self.frame.deformation,
        )


def canvas_label(
    label: str,
    options: DisplayOptions,
    state: Stack | None = None,
) -> str:
    """A physical picture's caption head: what of the section (with *state*,
    the raw channels' display properties), and any atlas under it."""
    under = ""
    if options.atlas_images and options.atlas_opacity > 0 and MODE_RULES[options.mode].opacity:
        under = f"  atlas {options.atlas_name()} under at {options.atlas_opacity:g}"
    return label + options.section_tag(state) + under


def _shown_render(
    ws: Workspace,
    state: Stack,
    record: Section,
    section: Any,
    um_per_px: float,
    options: DisplayOptions,
    edge: int,
    span: float,
) -> tuple[Image.Image, float, tuple[float, float]]:
    """The render a picture of *record* at *edge* is drawn from when its
    window spans *span* of the canvas (:func:`shown_section`): large enough
    that the window comes out at *edge*, never past the working copy."""
    render_edge = int(math.ceil(edge / span))
    if render_edge > PREVIEW_LONG_EDGE:
        render_edge = min(render_edge, max(ws.working_source(record.id)[0].size))
    return shown_section(
        ws,
        record,
        section,
        um_per_px,
        options.look(state, record),
        long_edge=render_edge,
    )


def canvas_layers(
    ws: Workspace,
    state: Stack,
    record: Section,
    section: Any,
    um_per_px: float,
    position: float,
    params: dict[str, float] | np.ndarray,
    options: DisplayOptions,
    *,
    mode: str | None = None,
    pivot: tuple[float, float] | None = None,
    section_offset: tuple[int, int] = (0, 0),
    label: str = "",
    long_edge: int | None = None,
    matrix_label: str = "fitted matrix",
    warp_record: DeformableRecord | None = None,
) -> CanvasLayers:
    """The physical canvas layers of one section at one placement.

    *section* is the working frame a transform is computed on; the
    picture is drawn from the render the options ask for (a section
    image, or raw channels together), large enough that the picture, zoom
    included, comes out at *long_edge* (None: ``options.long_edge``)
    unless the section's working copy has fewer pixels, with a matrix and
    the pivot carried onto it. The one builder of every placement
    picture. *warp_record* (a `DeformableRecord` on this placement)
    resamples the section into its placed-atlas frame first, so the picture
    shows the full registration: linear placement plus deformation. A zoom's
    window is given against the unzoomed picture's content size, which comes
    from the canvas geometry and *long_edge* without drawing it.
    """
    edge = int(long_edge or options.long_edge)
    window: list[float] = []
    if not options.full_view:
        whole, whole_um, _ = _shown_render(
            ws, state, record, section, um_per_px, options, edge, 1.0
        )
        unzoomed = canvas_geometry(
            whole.size,
            whole_um,
            ws.atlas,
            position,
            state.plane,
            record.pitch_deg,
            record.yaw_deg,
        )
        window = options.window(unzoomed_content_size(unzoomed.size, edge))
    span = (
        min(max(window[2] - window[0], 1e-3), max(window[3] - window[1], 1e-3), 1.0)
        if window
        else 1.0
    )
    shown, shown_um, (fx, fy) = _shown_render(
        ws, state, record, section, um_per_px, options, edge, span
    )
    in_section: tuple[float, float] | None = None
    if shown is not section:
        if isinstance(params, np.ndarray):
            params = rescale_section_matrix(params, fx, fy)
        if pivot is not None:
            ox, oy = section_offset
            in_section = ((pivot[0] - ox) * fx, (pivot[1] - oy) * fy)
    applied = None
    if warp_record is not None and record.deformation is not None:
        applied = record.deformation.record
    frame = CanvasFrame(
        section_id=record.id,
        section=shown,
        um_per_px=shown_um,
        cut=PlaneCut(state.plane, position, record.pitch_deg, record.yaw_deg),
        params=params,
        pivot=pivot if in_section is None else None,
        pivot_in_section=in_section,
        warp=warp_record,
        zoom=window,
        long_edge=edge,
        deformation=applied,
    )
    detail = (
        _file_detail(ws, record, options.look(state, record), shown.size, warp_record)
        if window
        else None
    )
    if warp_record is not None:
        from langslice.core.fits.deformable.render import warp_section_image

        shown = warp_section_image(shown, warp_record)
    layers = physical_layers(
        shown,
        shown_um,
        ws.atlas,
        position,
        state.plane,
        record.pitch_deg,
        record.yaw_deg,
        params,
        mode=mode or options.mode,
        zoom=window,
        zoom_pixels=options.zoom,
        atlas_opacity=options.atlas_opacity,
        outlines=options.layer,
        depth=options.depth,
        border_color=options.border_color,
        border_thickness=options.border_thickness,
        pivot=frame.pivot,
        pivot_in_section=in_section,
        label=canvas_label(label or record.id, options, state)
        + ("  uncalibrated" if ws.calibration(record.id)[0] is None else ""),
        long_edge=edge,
        atlas_picture=atlas_image_picture(
            ws, state, options.atlas_channels, position, angles=record.angles
        ),
        atlas_name=options.atlas_name(),
        regions=options.regions,
        matrix_label=matrix_label,
        template_lines=options.borders,
        detail=detail,
    )
    return CanvasLayers(layers=layers, frame=frame)


def compose_canvas(canvas: CanvasLayers) -> Canvas:
    """The captioned picture of *canvas* (:func:`compose_view`), with the
    frame and panel the job's saved layers are computed from."""
    view = compose_view(canvas.layers)
    return Canvas(image=view.image, frame=canvas.frame, panel=view.frame)


def draw_canvas(
    ws: Workspace,
    state: Stack,
    record: Section,
    section: Any,
    um_per_px: float,
    position: float,
    params: dict[str, float] | np.ndarray,
    options: DisplayOptions,
    *,
    mode: str | None = None,
    pivot: tuple[float, float] | None = None,
    section_offset: tuple[int, int] = (0, 0),
    label: str = "",
    long_edge: int | None = None,
    matrix_label: str = "fitted matrix",
    warp_record: DeformableRecord | None = None,
) -> Canvas:
    """The finished physical canvas picture of one section at one placement:
    :func:`canvas_layers` (its arguments) composed by :func:`compose_canvas`."""
    return compose_canvas(
        canvas_layers(
            ws,
            state,
            record,
            section,
            um_per_px,
            position,
            params,
            options,
            mode=mode,
            pivot=pivot,
            section_offset=section_offset,
            label=label,
            long_edge=long_edge,
            matrix_label=matrix_label,
            warp_record=warp_record,
        )
    )


def _file_detail(
    ws: Workspace,
    record: Section,
    look: Look,
    size: tuple[int, int],
    warp_record: DeformableRecord | None,
) -> SectionDetail:
    """A zoom's section pixels from the image file
    (:mod:`langslice.core.sections.native`):
    points of the *size* render the canvas is drawn from (turned and flipped;
    with *warp_record*, its warped picture), carried back through the warp
    and the turn to the working copy and read from the file at its own
    resolution, in *look*. None (the render's own pixels) when the file cannot
    be read."""
    from langslice.core.sections import native

    def detail(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
        try:
            if warp_record is not None:
                from langslice.core.fits.deformable.render import warp_source_points

                x, y = warp_source_points(warp_record, size, x, y)
            ux, uy = native.unoriented_points(x, y, size, record.rotation_deg, record.flip)
            width, height = (size[1], size[0]) if int(record.rotation_deg) % 180 else size
            source, _factor = ws.working_source(record.id)
            wx = (ux + 0.5) * source.size[0] / float(width) - 0.5
            wy = (uy + 0.5) * source.size[1] / float(height) - 0.5
            found = native.section_pixels(ws, record, look, wx, wy)
        except Exception:
            logger.warning(
                "zoom of %s: the image file could not be read; drawn from its working copy",
                record.id,
                exc_info=True,
            )
            return None
        return found.rgb, found.inside, found.enlarged

    return detail


def transform_words(section: Section, kind: str, *, warp: bool = False, index: bool = False) -> str:
    """The placement a picture of *section* is drawn under, for its caption:
    the transform's kind and, for a stored one, its knobs
    (:func:`langslice.core.pictures.canvas.knob_words`; in parentheses for the
    index
    caption, *index*); then ``+ deformation`` when *warp* is drawn."""
    words = f"{kind} transform"
    transform = section.transform
    knobs = {}
    if kind != "identity" and transform is not None and transform.physical is not None:
        knobs = transform.physical.to_json()
    if knobs and all(key in knobs for key in IDENTITY_KNOBS):
        words += f" ({knob_words(knobs, ', ')})" if index else f" {knob_words(knobs)}"
    return words + (" + deformation" if warp else "")


def orientation_words(record: Section) -> str:
    """The section's quarter turn and mirror for a caption (`` turned 90
    flipped``), empty when it has neither."""
    words = (f" turned {record.rotation_deg}" if record.rotation_deg else "") + (
        " flipped" if record.flip else ""
    )
    return words


def stored_placement(
    section: Section,
    rendered: Image.Image,
) -> tuple[Any, str]:
    """``(params or matrix, kind)`` of the section's in-plane transform.

    The six stored numbers are the exact map (shear included); a section
    without a transform is drawn at identity. *rendered* is the section's
    render the map is drawn on.
    """
    transform = section.transform
    if transform is not None and len(transform.params) == 6:
        return (denormalized_affine(transform.params, rendered.size), transform.kind or "stored")
    return dict(IDENTITY_KNOBS), "identity"


def current_warp(
    store: RecordStore,
    state: Stack,
    section: Section,
) -> DeformableRecord | None:
    """The section's applied deformation record from *store* (a
    :class:`~langslice.core.fits.deformation.RecordStore`), or None (none held,
    stale, or unreadable)."""
    if section.deformation is None:
        return None
    try:
        return store.current(state, section)
    except Exception:
        logger.warning("Deformation record unreadable for %s", section.id, exc_info=True)
        return None


@dataclass(frozen=True)
class PlacedLayers:
    """One section-position pair's layers on the physical canvas
    (``canvas``). ``row``: the pair's facts (calibration, the transform
    drawn, whether a deformation was drawn)."""

    canvas: CanvasLayers
    row: dict[str, Any]


@dataclass(frozen=True)
class Placed:
    """One section-position pair's finished picture on the physical canvas
    (``canvas``, whose ``image`` it is). ``row``: the pair's facts
    (calibration, the transform drawn, whether a deformation was drawn)."""

    image: Image.Image
    row: dict[str, Any]
    canvas: Canvas


Working = dict[str, tuple[Image.Image, float, str]]


def placement_layers(
    ws: Workspace,
    state: Stack,
    record: Section,
    position: float,
    options: DisplayOptions,
    working: Working,
    *,
    store: RecordStore | None = None,
    label_note: str = "",
) -> PlacedLayers:
    """One section-position pair's layers: the physical canvas in the
    options' mode (:data:`langslice.core.pictures.canvas.VIEW_MODES`; for
    ``overlay`` the section alone, the atlas borders' coverage, the frame and
    the scale bar's place), the section under its complete current
    registration — the stored in-plane transform
    (identity when it has none) and, at the position it was fitted at, the
    applied deformation from *store* (unless the options' ``deformation`` is
    ``none``). *working* caches each section's working frame for the call.
    *label_note* follows the section's name in the burned label (``look``'s
    ``, registration 3 (not held)``). :func:`placement_pictures` composes
    these layers into the picture the agent is shown.
    """
    if record.id not in working:
        section = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
        working[record.id] = (section, *calibrate(state, ws, record, section))
    section, um_per_px, source = working[record.id]
    row: dict[str, Any] = {"calibration": {"um_per_px": round(um_per_px, 3), "source": source}}
    params, kind = stored_placement(record, section)
    warp = (
        current_warp(store, state, record)
        if store is not None
        and options.deformation == "applied"
        and position == record.position_mm
        and options.mode in WARPED_PLACEMENT_MODES
        else None
    )
    canvas = canvas_layers(
        ws,
        state,
        record,
        section,
        um_per_px,
        position,
        params,
        options,
        label=f"{record.id}{orientation_words(record)}{label_note} vs atlas {position:.2f} mm",
        matrix_label=transform_words(record, kind, warp=warp is not None),
        warp_record=warp,
    )
    row["transform"] = kind
    row["transform_words"] = transform_words(record, kind, index=True)
    if warp is not None:
        row["deformation_drawn"] = True
    elif (
        options.mode in WARPED_PLACEMENT_MODES
        and record.deformation
        and position == record.position_mm
        and options.deformation == "applied"
    ):
        row["deformation_drawn"] = False
    return PlacedLayers(canvas=canvas, row=row)


def placement_pictures(
    ws: Workspace,
    state: Stack,
    record: Section,
    position: float,
    options: DisplayOptions,
    working: Working,
    *,
    store: RecordStore | None = None,
    label_note: str = "",
) -> Placed:
    """One section-position pair's finished picture: :func:`placement_layers`
    (its arguments) composed by :func:`compose_canvas`."""
    placed = placement_layers(
        ws, state, record, position, options, working, store=store, label_note=label_note
    )
    canvas = compose_canvas(placed.canvas)
    return Placed(image=canvas.image, row=placed.row, canvas=canvas)


@dataclass(frozen=True)
class Staged:
    """One section ready to be drawn or measured on its physical canvas."""

    record: Section
    section: Any
    um_per_px: float
    calibration_source: str
    geometry: CanvasGeometry
    params: dict[str, float]
    pivot: tuple[float, float] | None
    pivot_frac: list[float] = field(default_factory=list)

    @property
    def pivot_in_section(self) -> tuple[float, float] | None:
        """The pivot on the SECTION's frame, which the six numbers live on."""
        if self.pivot is None:
            return None
        ox, oy = self.geometry.section_offset
        return (self.pivot[0] - ox, self.pivot[1] - oy)

    @property
    def calibration(self) -> dict[str, Any]:
        return {
            "section_um_per_px": round(self.um_per_px, 4),
            "source": self.calibration_source,
        }

    def matrix(self, params: dict[str, float] | None = None) -> Any:
        """The canvas-pixel 2x3 of *params* (default: the staged ones).

        Built on the canvas frame directly: width and height cancel out of the
        physical translation, so this is the very map the picture shows.
        """
        return physical_affine_matrix(
            size=self.geometry.size,
            um_per_px=self.um_per_px,
            pivot=self.pivot,
            **(params if params is not None else self.params),
        )


def stage(
    ws: Workspace,
    state: Stack,
    record: Section,
    params: dict[str, float],
    pivot: object,
) -> Staged:
    """*record* with the knobs *params*, its working
    frame, calibration and canvas, and *pivot* ("canvas" or ``[fx, fy]``
    fractions of the canvas) resolved onto it.

    Raises :class:`Refused` ``IO_ERROR`` when the atlas plane
    cannot be drawn there, ``BAD_ARGUMENT`` when the pivot is not one of those.
    """
    section = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, source = calibrate(state, ws, record, section)
    try:
        geometry = canvas_geometry(
            section.size,
            um_per_px,
            ws.atlas,
            record.position_mm,
            state.plane,
            record.pitch_deg,
            record.yaw_deg,
        )
    except Exception as exc:
        logger.warning("transform: atlas render failed for %s: %s", record.id, exc)
        raise Refused(RefusalCode.IO_ERROR, message=str(exc)) from exc
    try:
        point = pivot_on_canvas(pivot, geometry)
    except ValueError as exc:
        raise Refused(RefusalCode.BAD_ARGUMENT, message=str(exc)) from exc
    width, height = geometry.size
    centre = point or (width / 2.0, height / 2.0)
    return Staged(
        record=record,
        section=section,
        um_per_px=um_per_px,
        calibration_source=source,
        geometry=geometry,
        params=params,
        pivot=point,
        pivot_frac=[round(centre[0] / width, 4), round(centre[1] / height, 4)],
    )
