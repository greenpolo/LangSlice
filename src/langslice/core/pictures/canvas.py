"""The physical canvas: a section and its atlas section at true scale, drawn.

:func:`canvas_geometry` places the atlas on the section's frame,
:func:`physical_layers` draws the picture's layers in one of
:data:`VIEW_MODES` (:class:`PlacementLayers`, with the
:class:`~langslice.core.pictures.frame.Frame` of their pixels) and
:func:`compose_view` composes the finished, captioned picture.
:func:`canvas_layers` draws one section at one placement (the render a zoom
needs, the applied deformation) and :func:`placement_layers` one section
under its complete current registration: the core of ``look``'s ``overlay``
pictures, every change tool's picture of what it wrote and ``mark_damage``'s.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.borders import (
    HIGHLIGHT_WIDTH,
    atlas_um_per_px,
    is_dark_background,
    region_outlines,
)
from langslice.core.atlas.levels import OVERLAY_DEPTH
from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.atlas.regions import RegionSet
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.fits.affine import calibrate
from langslice.core.fits.deformable.record import DeformableRecord
from langslice.core.geometry.affine import (
    denormalized_affine,
    orientation_matrix,
    physical_affine_matrix,
    resize_long_edge,
    turned,
)
from langslice.core.geometry.image import Image as Grid
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.pictures.atlas_plane import template_picture
from langslice.core.pictures.captions import ScaleBar, caption, draw_scale_bar, scale_bar
from langslice.core.pictures.frame import AtlasView, Frame, section_view
from langslice.core.pictures.lines import (
    AUTO_BORDER_COLOR,
    REGION_CONTEXT_ALPHA,
    border_words,
    cased_coverage,
    lay_cased,
    line_coverage,
    region_polys,
    resolve_border_color,
    zoom_box,
)
from langslice.core.pictures.options import MODE_RULES, DisplayOptions
from langslice.core.pictures.panels import atlas_image_picture
from langslice.core.pictures.picture import Picture
from langslice.core.sections.images import Look
from langslice.core.sections.renders import (
    PREVIEW_LONG_EDGE,
    render_slice,
    rescale_section_matrix,
    shown_section,
)
from langslice.core.space import Plane
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.fits.deformation import RecordStore

WORKING_MARGIN = 0.12

SectionDetail = Callable[[np.ndarray, np.ndarray], "tuple[np.ndarray, np.ndarray, float] | None"]


@dataclass(frozen=True)
class CanvasGeometry:
    """Where the section and the atlas sit on one millimetre-true canvas.

    The canvas IS the section's frame, grown symmetrically when the atlas
    anatomy at true scale would not fit, so both frames share a centre (the
    transform's rotation centre is then the same in either).
    """

    size: tuple[int, int]
    um_per_px: float
    section_offset: tuple[int, int]
    atlas_scale: float
    atlas_offset: tuple[float, float]
    annotation: np.ndarray

    def plane_to_section_frame(self) -> np.ndarray:
        """3x3 from native atlas-plane pixels to the section's own frame (the
        canvas less the section's offset): the unplaced section, the other
        way round."""
        sx, sy = self.section_offset
        ax, ay = self.atlas_offset
        return np.array(
            [[self.atlas_scale, 0.0, ax - sx], [0.0, self.atlas_scale, ay - sy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


def canvas_geometry(
    section_size: tuple[int, int],
    section_um_per_px: float,
    atlas: Any,
    position_mm: float,
    plane: Plane,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    *,
    margin: float = WORKING_MARGIN,
) -> CanvasGeometry:
    """Place an atlas section on a section's frame at TRUE physical scale.

    The atlas is scaled by ``atlas um/px / canvas um/px``, never fitted to the
    canvas (fit-to-canvas can make the atlas plate two thirds of the tissue's
    size). Its ANATOMY (the annotation's bounding box, not the empty margins
    of the atlas frame) is centred on the canvas centre, and the canvas grows
    to hold the larger of section and anatomy plus *margin* of black on every
    side, so the atlas does not run out of frame during x/y moves.
    """
    ann = AtlasPlanes.at(atlas, plane, position_mm, pitch_deg, yaw_deg).sample(ANNOTATION)
    scale = atlas_um_per_px(atlas) / float(section_um_per_px)
    ys, xs = np.nonzero(ann)
    if ys.size:
        cx = float(xs.min() + xs.max() + 1) / 2.0
        cy = float(ys.min() + ys.max() + 1) / 2.0
        extent = (float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))
    else:
        cx, cy = ann.shape[1] / 2.0, ann.shape[0] / 2.0
        extent = (float(ann.shape[1]), float(ann.shape[0]))

    body_w = max(section_size[0], extent[0] * scale)
    body_h = max(section_size[1], extent[1] * scale)
    width = int(np.ceil(body_w * (1.0 + 2.0 * margin)))
    height = int(np.ceil(body_h * (1.0 + 2.0 * margin)))
    return CanvasGeometry(
        size=(width, height),
        um_per_px=float(section_um_per_px),
        section_offset=((width - section_size[0]) // 2, (height - section_size[1]) // 2),
        atlas_scale=scale,
        atlas_offset=(width / 2.0 - cx * scale, height / 2.0 - cy * scale),
        annotation=ann,
    )


VIEW_MODES = ("overlay", "section", "template")


def _background_color(section: Image.Image) -> tuple[int, int, int]:
    """The section's own border color, so padding does not read as anatomy."""
    arr = np.asarray(section.convert("RGB"), dtype=np.uint8)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    r, g, b = (int(v) for v in np.median(border, axis=0))
    return (r, g, b)


def _shift(offset: tuple[float, float]) -> np.ndarray:
    return np.array([[1.0, 0.0, offset[0]], [0.0, 1.0, offset[1]], [0.0, 0.0, 1.0]])


def _as_3x3(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([np.asarray(matrix, dtype=np.float64), [0.0, 0.0, 1.0]])


def _patch_window(
    shape: tuple[int, int], patch: np.ndarray, offset: tuple[float, float]
) -> tuple[int, int, np.ndarray]:
    """``(y, x, clipped patch)`` for pasting *patch* at *offset* on *shape*.

    Clips on every edge, since the atlas frame's empty margins may hang over
    any of them; the patch is empty when nothing lands.
    """
    x0, y0 = (int(round(v)) for v in offset)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    height, width = shape
    return y0, x0, patch[sy0 : sy0 + height - y0, sx0 : sx0 + width - x0]


def _template_patch(
    atlas: Any,
    position_mm: float,
    plane: Plane,
    pitch_deg: float,
    yaw_deg: float,
    geometry: CanvasGeometry,
    picture: Image.Image | None = None,
) -> tuple[int, int, np.ndarray]:
    """The atlas image resized to the canvas's scale, ready to paste.

    *picture* is the atlas image on the native plane grid; None is the atlas
    reference template.
    """
    template = (
        picture
        if picture is not None
        else template_picture(AtlasPlanes.at(atlas, plane, position_mm, pitch_deg, yaw_deg))
    )
    rows, cols = geometry.annotation.shape[:2]
    if template.size != (cols, rows):
        template = template.resize((cols, rows), Image.Resampling.BILINEAR)
    scale = geometry.atlas_scale
    resized = template.convert("RGB").resize(
        (max(1, round(cols * scale)), max(1, round(rows * scale))),
        Image.Resampling.LANCZOS,
    )
    width, height = geometry.size
    return _patch_window(
        (height, width), np.asarray(resized, dtype=np.uint8), geometry.atlas_offset
    )


def _blend_template(
    canvas: np.ndarray,
    atlas: Any,
    position_mm: float,
    plane: Plane,
    pitch_deg: float,
    yaw_deg: float,
    geometry: CanvasGeometry,
    opacity: float,
    picture: Image.Image | None = None,
) -> None:
    """Blend the atlas image under the outlines, at the same placement."""
    y0, x0, patch = _template_patch(
        atlas, position_mm, plane, pitch_deg, yaw_deg, geometry, picture
    )
    if patch.size == 0:
        return
    window = canvas[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]]
    lit = patch.max(axis=2) > 0
    window[lit] = (window[lit] * (1.0 - opacity) + patch[lit] * opacity).astype(np.uint8)


def _to_screen(
    canvas: np.ndarray, box: tuple[int, int, int, int], long_edge: int | None
) -> tuple[np.ndarray, float]:
    """Crop to *box* then resize, returning ``(rgb, canvas px -> output px)``.

    Cropping BEFORE the resize makes a zoom real magnification. Lines and the
    bar are drawn after this, at output resolution.
    """
    x0, y0, x1, y1 = box
    cropped = canvas[y0:y1, x0:x1]
    image = Image.fromarray(cropped, mode="RGB")
    factor = 1.0
    if long_edge is not None:
        image = resize_long_edge(image, long_edge)
        factor = image.width / float(cropped.shape[1])
    return np.asarray(image, dtype=np.uint8).copy(), factor


def placement_matrices(
    section_size: tuple[int, int],
    um_per_px: float,
    section_offset: tuple[int, int],
    params: dict[str, float] | np.ndarray,
    *,
    pivot: tuple[float, float] | None = None,
    pivot_in_section: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(section matrix, canvas matrix)`` of one placement on its canvas.

    The section matrix maps the section's own frame (pixels of the render of
    *section_size*, x/y) onto itself, from the knobs about the pivot or a
    ready 2x3; the canvas matrix (2x3) is the same map with the section
    pasted at *section_offset*. *pivot* is on the canvas, *pivot_in_section*
    on the section's frame (it wins).
    """
    ox, oy = (float(v) for v in section_offset)
    if isinstance(params, np.ndarray):
        section_matrix = np.asarray(params, dtype=np.float64)
    else:
        section_matrix = physical_affine_matrix(
            size=section_size,
            um_per_px=um_per_px,
            pivot=pivot_in_section
            if pivot_in_section is not None
            else None
            if pivot is None
            else (pivot[0] - ox, pivot[1] - oy),
            **params,
        )
    matrix = (_shift((ox, oy)) @ _as_3x3(section_matrix) @ _shift((-ox, -oy)))[:2]
    return section_matrix, matrix


@dataclass(frozen=True)
class PlacementLayers:
    """A placement picture as layers, before anything is burned into it.

    *section* is the section on the canvas (atlas image under it at the asked
    opacity, an applied warp in it), cropped and sized to the content: RGB, no
    atlas border, scale bar or caption. The atlas borders are float32 [0, 1]
    coverage arrays on that grid: *borders* the context lines and
    *highlighted* the highlighted outlines (zeros without any), at
    *line_width* (highlighted ones
    :data:`~langslice.core.atlas.borders.HIGHLIGHT_WIDTH` times as thick),
    before colour; *borders_casing* and *highlighted_casing* the same lines
    :data:`CASING_PX` wider each side. :func:`compose_view` lays them cased in
    *border_color* (None when no line is drawn; the casing is the other of
    black and white), the context ones at *context_alpha*. *frame* is where
    the content's pixels are (the section view is the render's, before any
    deformation), *geometry* the canvas it was cut from, *lines* and
    *highlighted_lines* the atlas outlines drawn (native plane pixels).
    *um_per_px* is the content's scale, *from_file* (a zoom whose section was
    read from the image file) how many content pixels one file pixel spans,
    *warp* the deformation drawn and *deformation* its folder (relative to the
    job folder). *scale_bar* is where the bar is drawn (None when it does not
    fit); *caption* the words under the picture, at least *caption_width*
    wide.
    """

    section: Image.Image
    borders: np.ndarray
    borders_casing: np.ndarray
    highlighted: np.ndarray
    highlighted_casing: np.ndarray
    context_alpha: float
    frame: Frame
    geometry: CanvasGeometry
    lines: tuple[np.ndarray, ...]
    highlighted_lines: tuple[np.ndarray, ...]
    line_width: float
    border_color: str | None
    um_per_px: float
    from_file: float | None
    scale_bar: ScaleBar | None
    caption: str
    caption_width: int
    warp: DeformableRecord | None = None
    deformation: str | None = None

    @property
    def border_word(self) -> str:
        """How the drawn lines are worded in a caption (``black,
        white-edged``); empty when none are drawn."""
        return border_words(self.border_color) if self.border_color else ""

    @property
    def coverage(self) -> np.ndarray:
        """Every drawn atlas line's coverage at full strength."""
        return np.maximum(self.borders, self.highlighted)


def content_edge(long_edge: int | None, box: tuple[int, int, int, int], zoomed: bool) -> int | None:
    """The long edge a crop of the canvas at *box* is sized to: *long_edge*,
    or the crop's own when smaller (never upsampled) unless the crop is a
    zoom, which is enlarged to *long_edge*; None keeps canvas pixels."""
    if long_edge is None:
        return None
    if zoomed:
        return max(1, int(long_edge))
    return max(1, min(int(long_edge), max(box[2] - box[0], box[3] - box[1])))


def content_size(box: tuple[int, int, int, int], edge: int | None) -> tuple[int, int]:
    """The ``(width, height)`` a crop at *box* has when sized to *edge*
    (:func:`content_edge`), as
    :func:`langslice.core.geometry.affine.resize_long_edge` gives it."""
    width, height = box[2] - box[0], box[3] - box[1]
    if edge is None or max(width, height) == edge:
        return (width, height)
    scale = edge / float(max(width, height))
    return (max(1, round(width * scale)), max(1, round(height * scale)))


def unzoomed_content_size(canvas_size: tuple[int, int], long_edge: int) -> tuple[int, int]:
    """The content size of the whole canvas of *canvas_size* at *long_edge*,
    which a zoom's window is given against: computed, not drawn."""
    whole = (0, 0, canvas_size[0], canvas_size[1])
    return content_size(whole, content_edge(long_edge, whole, False))


def physical_layers(
    section: Image.Image,
    section_um_per_px: float,
    atlas: Any,
    position_mm: float,
    plane: Plane,
    pitch_deg: float,
    yaw_deg: float,
    params: dict[str, float] | np.ndarray,
    *,
    mode: str = "overlay",
    zoom: list[float] | None = None,
    zoom_pixels: Sequence[float] = (),
    atlas_opacity: float = 0.0,
    border_color: str = AUTO_BORDER_COLOR,
    border_thickness: float,
    outlines: str = "all",
    depth: int = OVERLAY_DEPTH,
    pivot: tuple[float, float] | None = None,
    label: str = "",
    long_edge: int | None = None,
    pivot_in_section: tuple[float, float] | None = None,
    atlas_picture: Image.Image | None = None,
    atlas_name: str = "template",
    regions: RegionSet | None = None,
    matrix_label: str = "fitted matrix",
    template_lines: bool = False,
    detail: SectionDetail | None = None,
    oriented: tuple[str, int, bool] | None = None,
) -> PlacementLayers:
    """The alignment screen in one of :data:`VIEW_MODES`, as layers.

    Every view is built on the SAME millimetre-true canvas and crop, so a
    number read off one is the number on the others:

    * ``overlay``: the warped section with the atlas region outlines, and the
      atlas image blended under them at *atlas_opacity*.
    * ``section``: the warped section alone, no lines.
    * ``template``: the atlas image alone; *template_lines* adds *outlines*.

    *zoom* is ``[x0, y0, x1, y1]`` in fractions of the CANVAS (the tools take
    pixels; see :func:`langslice.core.pictures.options.zoom_fractions`). The
    crop happens before sizing, so it is real magnification up to the canvas's
    own pixels: the long edge is *long_edge*, or the crop's when smaller
    (never upsampled; ``None`` is canvas pixels one to one). A caller wanting
    a magnified zoom draws the canvas from a larger render. The scale bar is
    for the magnified micrometres per pixel. *zoom_pixels* is the zoom as the
    caller gave it (pixels of the unzoomed picture), for the caption.

    *outlines* picks which atlas lines are drawn: every boundary between
    regions at ontology *depth* (``all``) or none (``none``). *border_color*
    is the core colour of the cased line: "black", "white" or
    :data:`AUTO_BORDER_COLOR` ("auto", the default; from the lightness under
    the lines). *border_thickness* (the core) is 0.25..8 output pixels,
    unchanged by zoom or canvas resolution.

    *pivot* is the rotation/scale centre in CANVAS pixels (``None``: the
    centre). *pivot_in_section* gives it on the SECTION's frame instead and
    wins: a picture drawn from a larger render knows its pivot only relative
    to the section.

    *atlas_picture* is the atlas image on the native plane grid (None: the
    reference template), named *atlas_name* in captions. *regions* (``[(name,
    ids)]``) are drawn at full strength and
    :data:`~langslice.core.atlas.borders.HIGHLIGHT_WIDTH` times as thick in
    every mode, the *outlines* layer then at :data:`REGION_CONTEXT_ALPHA`.
    *matrix_label* names a ready matrix in the caption.

    *detail*, for a zoom of the ``overlay`` or ``section`` view, gives the
    section's pixels at points of *section* (pixels, centres at integers):
    the zoom shows them in place of *section*'s own. It answers ``(rgb,
    inside, enlarged)`` or None (the section's own pixels then).

    *oriented* (``(section id, quarter turn, flip)``) gives the frame its
    section view, on *section*'s pixels.
    """
    geometry = canvas_geometry(
        section.size,
        section_um_per_px,
        atlas,
        position_mm,
        plane,
        pitch_deg,
        yaw_deg,
    )
    fill = _background_color(section)
    canvas = Image.new("RGB", geometry.size, fill)
    canvas.paste(section.convert("RGB"), geometry.section_offset)

    section_matrix, matrix = placement_matrices(
        section.size,
        geometry.um_per_px,
        geometry.section_offset,
        params,
        pivot=pivot,
        pivot_in_section=pivot_in_section,
    )
    warped = cv2.warpAffine(
        np.asarray(canvas, dtype=np.uint8),
        matrix,
        geometry.size,
        flags=cv2.INTER_LINEAR,
        borderValue=fill,
    )

    dark = is_dark_background(section)
    layer = str(outlines or "all").strip().lower()
    atlas_lines = (
        []
        if layer == "none"
        else region_outlines(
            atlas, position_mm, depth=depth, plane=plane, pitch_deg=pitch_deg, yaw_deg=yaw_deg
        )
    )

    highlighted: list[np.ndarray] = []
    sides_note = ""
    if regions:
        linear = _as_3x3(section_matrix)[:2, :2]
        sides = regions.sides_on(
            AtlasPlanes.at(atlas, plane, position_mm, pitch_deg, yaw_deg),
            np.linalg.inv(linear) * geometry.atlas_scale,
        )
        highlighted = region_polys(geometry.annotation, regions, sides)
        if sides is not None and sides.shown_names is not None and np.linalg.det(linear) < 0:
            sides_note = " (the picture's halves; this placement mirrors the section)"
    atlas_head = f"atlas {atlas_name}"

    def _template_canvas() -> np.ndarray:
        plate = np.zeros_like(warped)
        _blend_template(
            plate,
            atlas,
            position_mm,
            plane,
            pitch_deg,
            yaw_deg,
            geometry,
            opacity=1.0,
            picture=atlas_picture,
        )
        return plate

    lines = True
    if mode not in VIEW_MODES:
        raise ValueError(f"mode must be one of {VIEW_MODES}; got {mode!r}")
    box = zoom_box(zoom, geometry.size)
    zoomed = box != (0, 0, geometry.size[0], geometry.size[1])
    bare = warped.copy() if detail is not None and zoomed and mode != "template" else None
    opacity = float(np.clip(atlas_opacity, 0.0, 1.0))
    if mode == "section":
        drawn = warped
        head = label or "section"
        lines = False
    elif mode == "template":
        drawn = _template_canvas()
        head = atlas_head
        lines = template_lines
    else:
        if atlas_opacity > 0.0:
            _blend_template(
                warped,
                atlas,
                position_mm,
                plane,
                pitch_deg,
                yaw_deg,
                geometry,
                opacity=opacity,
                picture=atlas_picture,
            )
        drawn = warped
        head = label or "section"

    drawn_polys = (list(atlas_lines) if lines else []) + list(highlighted)
    coverage = (
        line_coverage(
            drawn.shape[:2],
            drawn_polys,
            thickness=max(float(border_thickness), 1.0),
            scale=geometry.atlas_scale,
            offset=geometry.atlas_offset,
        )
        if drawn_polys
        else None
    )
    line_color, line_width = resolve_border_color(
        border_color,
        border_thickness,
        rgb=np.asarray(drawn),
        coverage=coverage,
    )

    knobs = matrix_label if isinstance(params, np.ndarray) else knob_words(params)

    edge = content_edge(long_edge, box, zoomed)
    screen, factor = _to_screen(drawn, box, edge)
    from_file: float | None = None
    if bare is not None and detail is not None:
        found = _detailed_screen(bare, box, edge, matrix, geometry.section_offset, detail)
        if found is not None:
            screen, from_file = found
            if mode == "overlay" and opacity > 0.0:
                _blend_screen(screen, _template_canvas(), box, edge, opacity)
    shape = screen.shape[:2]
    reach = {
        "scale": geometry.atlas_scale,
        "offset": geometry.atlas_offset,
        "origin": box[:2],
        "factor": factor,
    }
    borders, borders_casing = cased_coverage(
        shape, atlas_lines if lines else [], thickness=line_width, **reach
    )
    emphasised, emphasised_casing = cased_coverage(
        shape, highlighted, thickness=line_width * HIGHLIGHT_WIDTH, **reach
    )
    text = (
        f"{head} @ {position_mm:.3f} mm  pitch {pitch_deg:.2f} yaw {yaw_deg:.2f}\n"
        f"{knobs}  canvas {geometry.um_per_px:.2f} um/px"
    ).strip()
    if mode != "overlay" or zoomed or abs(float(factor) - 1.0) > 0.02:
        where = f"  zoom {[round(float(v)) for v in zoom_pixels]} px" if zoom_pixels else ""
        text += f"\n{mode}{where}  view {geometry.um_per_px / factor:.2f} um/px"
        if from_file is not None:
            text += "  section from its image file" + (
                f" (file pixels enlarged x{from_file:.1f})" if from_file > 1.05 else ""
            )
        elif factor > 1.05:
            text += f" (canvas pixels enlarged x{factor:.1f})"
    if regions:
        text += "  regions " + ",".join(regions.names) + sides_note
    width, height = shape[1], shape[0]
    bx, by = box[0], box[1]
    ox, oy = geometry.atlas_offset
    scale = geometry.atlas_scale
    step = 1.0 / (factor * scale)
    to_native = np.array(
        [
            [step, 0.0, (bx - ox) / scale],
            [0.0, step, (by - oy) / scale],
            [0.0, 0.0, 1.0],
        ]
    )
    rows, cols = geometry.annotation.shape[:2]
    atlas_view = AtlasView(
        plane,
        SlicePlane(position_mm, pitch_deg, yaw_deg),
        Grid.grid((height, width), to_native),
        (int(cols), int(rows)),
        None if oriented is None else oriented[0],
    )
    canvas_to_content = np.array(
        [[factor, 0.0, -bx * factor], [0.0, factor, -by * factor], [0.0, 0.0, 1.0]]
    )
    placed = canvas_to_content @ (_shift(geometry.section_offset) @ _as_3x3(section_matrix))
    section_part = (
        None
        if oriented is None
        else section_view(
            oriented[0],
            oriented[1],
            oriented[2],
            (width, height),
            np.linalg.inv(placed),
            section.size,
        )
    )
    return PlacementLayers(
        section=Image.fromarray(screen, mode="RGB"),
        borders=borders,
        borders_casing=borders_casing,
        highlighted=emphasised,
        highlighted_casing=emphasised_casing,
        context_alpha=REGION_CONTEXT_ALPHA if regions else 1.0,
        frame=Frame((width, height), (0, 0), atlas_view, section_part),
        geometry=geometry,
        lines=tuple(atlas_lines) if lines else (),
        highlighted_lines=tuple(highlighted),
        line_width=float(line_width),
        border_color=line_color if drawn_polys else None,
        um_per_px=geometry.um_per_px / factor,
        from_file=from_file,
        scale_bar=scale_bar(shape, geometry.um_per_px / factor, dark),
        caption=text,
        caption_width=edge if zoomed and edge is not None else 0,
    )


def bordered_section(layers: PlacementLayers) -> np.ndarray:
    """*layers*' section (a copy, uint8 RGB) with the cased atlas borders laid
    on it in ``frame.border_color``: what :func:`compose_view` starts from."""
    screen = np.asarray(layers.section, dtype=np.uint8).copy()
    core = layers.border_color
    if core is not None:
        for line, casing, alpha in (
            (layers.borders, layers.borders_casing, layers.context_alpha),
            (layers.highlighted, layers.highlighted_casing, 1.0),
        ):
            if line.any():
                lay_cased(screen, core, line=line, casing=casing, alpha=alpha)
    return screen


def compose_view(layers: PlacementLayers) -> Image.Image:
    """The finished picture of *layers*: the section with the cased atlas
    borders laid on it, then the scale bar, then the caption band."""
    screen = bordered_section(layers)
    draw_scale_bar(screen, layers.scale_bar)
    return caption(
        Image.fromarray(screen, mode="RGB"), layers.caption, min_width=layers.caption_width
    )


def knob_words(params: Any, sep: str = "  ") -> str:
    """An in-plane transform's knobs for a caption: ``rot 0.3  scale
    0.990/1.086  shift -0.14/+0.00 mm`` (and the shear when not 0), the
    parts joined by *sep*."""
    parts = [
        f"rot {float(params['rotation_deg']):.1f}",
        f"scale {float(params['scale_x']):.3f}/{float(params['scale_y']):.3f}",
        f"shift {float(params['translate_x_mm']):+.2f}/{float(params['translate_y_mm']):+.2f} mm",
    ]
    if params.get("shear"):
        parts.append(f"shear {float(params['shear']):+.3f}")
    return sep.join(parts)


def _detailed_screen(
    bare: np.ndarray,
    box: tuple[int, int, int, int],
    edge: int | None,
    matrix: np.ndarray,
    offset: tuple[int, int],
    detail: SectionDetail,
) -> tuple[np.ndarray, float] | None:
    """The zoom of *bare* (the section alone on the canvas) with the
    section's pixels from *detail* wherever it has them, and how far they
    are enlarged; None when *detail* has none."""
    screen, _factor = _to_screen(bare, box, edge)
    rows, cols = screen.shape[:2]
    x0, y0, x1, y1 = box
    cx = x0 + (np.arange(cols, dtype=np.float64) + 0.5) * (x1 - x0) / cols - 0.5
    cy = y0 + (np.arange(rows, dtype=np.float64) + 0.5) * (y1 - y0) / rows - 0.5
    grid_x, grid_y = np.meshgrid(cx, cy)
    inverse = np.linalg.inv(_as_3x3(matrix))
    sx = inverse[0, 0] * grid_x + inverse[0, 1] * grid_y + inverse[0, 2] - offset[0]
    sy = inverse[1, 0] * grid_x + inverse[1, 1] * grid_y + inverse[1, 2] - offset[1]
    found = detail(sx, sy)
    if found is None:
        return None
    rgb, inside, enlarged = found
    screen[inside] = rgb[inside]
    return screen, float(enlarged)


def _blend_screen(
    screen: np.ndarray,
    plate: np.ndarray,
    box: tuple[int, int, int, int],
    edge: int | None,
    opacity: float,
) -> None:
    """The atlas image *plate* (zero where it has none) blended under
    *screen* at *opacity*, as :func:`_blend_template` blends it on the canvas."""
    shown, _factor = _to_screen(plate, box, edge)
    x0, y0, x1, y1 = box
    lit = (plate[y0:y1, x0:x1].max(axis=2) > 0).astype(np.uint8)
    lit = cv2.resize(lit, (screen.shape[1], screen.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    screen[lit] = (screen[lit] * (1.0 - opacity) + shown[lit] * opacity).astype(np.uint8)


logger = logging.getLogger(__name__)

IDENTITY_KNOBS: dict[str, float] = {
    "rotation_deg": 0.0,
    "scale_x": 1.0,
    "scale_y": 1.0,
    "translate_x_mm": 0.0,
    "translate_y_mm": 0.0,
}
WARPED_PLACEMENT_MODES = ("overlay", "section")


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
    window spans *span* of the canvas: large enough that the window comes out
    at *edge*, never past the working copy."""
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
    label: str = "",
    matrix_label: str = "fitted matrix",
    warp_record: DeformableRecord | None = None,
) -> PlacementLayers:
    """The physical canvas layers of one section at one placement.

    *section* is the working frame a transform is computed on; the picture is
    drawn from the render the options ask for, large enough that the picture,
    zoom included, comes out at ``options.long_edge`` unless the working copy
    has fewer pixels, with the matrix carried onto it. *warp_record* (a
    `DeformableRecord` on this placement) resamples the section into its
    placed-atlas frame first, so the picture shows linear placement plus
    deformation. A zoom's window is given against the unzoomed picture's
    content size, which comes from the canvas geometry and the long edge
    without drawing it.
    """
    edge = int(options.long_edge)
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
    if shown is not section and isinstance(params, np.ndarray):
        params = rescale_section_matrix(params, fx, fy)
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
        oriented=(record.id, record.rotation_deg, record.flip),
    )
    if warp_record is None or record.deformation is None:
        return layers
    view = layers.frame.section
    assert view is not None
    return replace(
        layers,
        frame=replace(layers.frame, section=replace(view, warp_key=record.deformation.key or "")),
        warp=warp_record,
        deformation=record.deformation.record,
    )


def compose_canvas(layers: PlacementLayers, mode: str, **facts: Any) -> Picture:
    """The captioned picture of *layers* (:func:`compose_view`) in *mode*,
    with its frame and borders; *facts* is what a reply tells of it."""
    section = layers.frame.section
    return Picture(
        compose_view(layers),
        sections=() if section is None else (section.id,),
        mode=mode,
        frame=layers.frame,
        parts={"borders": layers.coverage},
        deformation=layers.deformation,
        um_per_px=layers.um_per_px,
        facts=facts,
    )


def _file_detail(
    ws: Workspace,
    record: Section,
    look: Look,
    size: tuple[int, int],
    warp_record: DeformableRecord | None,
) -> SectionDetail:
    """A zoom's section pixels from the image file
    (:mod:`langslice.core.sections.native`): points of the *size* render the
    canvas is drawn from (with *warp_record*, its warped picture), carried
    back through the warp and the turn to the working copy and read from the
    file at its own resolution, in *look*. None (the render's own pixels)
    when the file cannot be read."""
    from langslice.core.sections import native

    def detail(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
        try:
            if warp_record is not None:
                from langslice.core.fits.deformable.render import warp_source_points

                x, y = warp_source_points(warp_record, size, x, y)
            turn = orientation_matrix(
                turned(size, record.rotation_deg), record.rotation_deg, record.flip
            )
            on_file = AffineTransform(turn).inverse().transform_points(np.stack([x, y], axis=-1))
            ux, uy = on_file[..., 0], on_file[..., 1]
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
    the transform's kind and, for a stored one, its knobs (in parentheses for
    the index caption, *index*); then ``+ deformation`` when *warp* is
    drawn."""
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


def placement_layers(
    ws: Workspace,
    state: Stack,
    record: Section,
    position: float,
    options: DisplayOptions,
    *,
    store: RecordStore | None = None,
    label_note: str = "",
) -> tuple[PlacementLayers, dict[str, Any]]:
    """One section-position pair's layers and the pair's facts
    (calibration, the transform drawn, whether a deformation was drawn): the
    physical canvas in the options' mode (``overlay`` gives the section alone,
    the atlas borders' coverage, the frame and the scale bar's place), with
    the section under its complete current registration: the stored in-plane
    transform (identity when it has none) and, at the position it was fitted
    at, the applied deformation from *store* (unless the options'
    ``deformation`` is ``none``). *label_note* follows the section's name in the burned
    label (``look``'s ``, registration 3 (not held)``).
    """
    section = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, source = calibrate(state, ws, record, section)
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
    layers = canvas_layers(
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
    return layers, row
