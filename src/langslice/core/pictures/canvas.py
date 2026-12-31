"""The overlay: a section and its atlas plane at true scale on one canvas, drawn."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes, SlicePlane
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.geometry.affine import (
    denormalized_affine,
    orientation_matrix,
    resize_long_edge,
    turned,
)
from langslice.core.geometry.calibration import calibrate
from langslice.core.geometry.image import Image as Grid
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.geometry.warp_fields import (
    warp_padding,
    warp_section_image,
    warp_source_points,
)
from langslice.core.pictures.atlas_plane import atlas_image_picture, template_picture
from langslice.core.pictures.borders import (
    HIGHLIGHT_WIDTH,
    atlas_um_per_px,
    is_dark_background,
    region_outlines,
)
from langslice.core.pictures.captions import ScaleBar, caption, scale_bar
from langslice.core.pictures.frame import AtlasView, Frame, section_view
from langslice.core.pictures.lines import (
    REGION_CONTEXT_ALPHA,
    Placing,
    border_core,
    border_words,
    cased_coverage,
    lay_cased,
    line_coverage,
    region_polys,
    zoom_box,
)
from langslice.core.pictures.requests import (
    BORDERS,
    OverlayRequest,
    atlas_channels,
    atlas_images_of,
    atlas_name,
    highlighted,
    section_look,
    shown_images,
    zoom_fractions,
)
from langslice.core.refusal import RefusedError
from langslice.core.sections import native
from langslice.core.sections.channels import colour_words
from langslice.core.sections.images import SectionLook
from langslice.core.sections.renders import (
    PREVIEW_LONG_EDGE,
    render_slice,
    rescale_section_matrix,
    shown_section,
)
from langslice.core.stack.deformable_record import DeformableRecord
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.stack.record_store import RecordStore

logger = logging.getLogger(__name__)
WORKING_MARGIN = 0.12
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class CanvasGeometry:
    """Where the section and the atlas sit on one millimetre-true canvas: the section's frame,
    grown symmetrically to hold the atlas anatomy at true scale, both centred."""

    size: tuple[int, int]
    um_per_px: float
    section_offset: tuple[int, int]
    atlas_scale: float
    atlas_offset: tuple[float, float]
    annotation: np.ndarray

    def plane_to_section_frame(self) -> np.ndarray:
        """3x3 from native atlas-plane pixels to the section's own frame."""
        sx, sy = self.section_offset
        ax, ay = self.atlas_offset
        return np.array(
            [[self.atlas_scale, 0.0, ax - sx], [0.0, self.atlas_scale, ay - sy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


def canvas_geometry(
    section_size: tuple[int, int],
    section_um_per_px: float,
    planes: AtlasPlanes,
    *,
    margin: float = WORKING_MARGIN,
) -> CanvasGeometry:
    """The atlas plane *planes* cuts on a section's frame at true scale (never fitted), centred,
    the canvas holding the larger of section and anatomy plus *margin* on every side."""
    ann = planes.sample(ANNOTATION)
    scale = atlas_um_per_px(planes.atlas) / float(section_um_per_px)
    ys, xs = np.nonzero(ann)
    if ys.size:
        cx = float(xs.min() + xs.max() + 1) / 2.0
        cy = float(ys.min() + ys.max() + 1) / 2.0
        extent = (float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))
    else:
        cx, cy = ann.shape[1] / 2.0, ann.shape[0] / 2.0
        extent = (float(ann.shape[1]), float(ann.shape[0]))
    width = int(np.ceil(max(section_size[0], extent[0] * scale) * (1.0 + 2.0 * margin)))
    height = int(np.ceil(max(section_size[1], extent[1] * scale) * (1.0 + 2.0 * margin)))
    return CanvasGeometry(
        size=(width, height),
        um_per_px=float(section_um_per_px),
        section_offset=((width - section_size[0]) // 2, (height - section_size[1]) // 2),
        atlas_scale=scale,
        atlas_offset=(width / 2.0 - cx * scale, height / 2.0 - cy * scale),
        annotation=ann,
    )


@dataclass(frozen=True)
class PlacementLayers:
    """An overlay as layers before anything is burned in: *section* the RGB content (section,
    atlas image under it, any warp applied); *borders* and *highlighted* float32 line coverages
    on it, each with a casing; *border_color* None when no line is drawn; *from_file* how many
    content pixels one image-file pixel spans on a zoom."""

    section: Image.Image
    borders: np.ndarray
    borders_casing: np.ndarray
    highlighted: np.ndarray
    highlighted_casing: np.ndarray
    context_alpha: float
    frame: Frame
    geometry: CanvasGeometry
    highlighted_lines: tuple[np.ndarray, ...]
    border_color: str | None
    um_per_px: float
    from_file: float | None
    scale_bar: ScaleBar | None
    caption: str
    caption_width: int
    warp: DeformableRecord | None = None

    @property
    def border_word(self) -> str:
        """How the drawn lines are worded in a caption; empty when none are drawn."""
        return border_words(self.border_color) if self.border_color else ""


def compose_view(layers: PlacementLayers) -> Image.Image:
    """The finished picture of *layers*: cased atlas borders, scale bar, then caption band."""
    image = layers.section.convert("RGB").copy()
    if layers.border_color is not None:
        pixels = np.asarray(image, dtype=np.uint8).copy()
        for line, casing, alpha in (
            (layers.borders, layers.borders_casing, layers.context_alpha),
            (layers.highlighted, layers.highlighted_casing, 1.0),
        ):
            if line.any():
                lay_cased(pixels, layers.border_color, line, casing, alpha)
        image = Image.fromarray(pixels, mode="RGB")
    if layers.scale_bar is not None:
        layers.scale_bar.paint(image, layers.frame)
    return caption(image, layers.caption, min_width=layers.caption_width)


def _shift(offset: tuple[float, float]) -> np.ndarray:
    return np.array([[1.0, 0.0, offset[0]], [0.0, 1.0, offset[1]], [0.0, 0.0, 1.0]])


def _as_3x3(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([np.asarray(matrix, dtype=np.float64), [0.0, 0.0, 1.0]])


def _blend_template(
    canvas: np.ndarray,
    planes: AtlasPlanes,
    geometry: CanvasGeometry,
    opacity: float,
    picture: Image.Image | None,
) -> None:
    """The atlas image (*picture*, else the template) blended on *canvas* at true scale."""
    template = picture if picture is not None else template_picture(planes)
    rows, cols = geometry.annotation.shape[:2]
    if template.size != (cols, rows):
        template = template.resize((cols, rows), Image.Resampling.BILINEAR)
    scale = geometry.atlas_scale
    size = (max(1, round(cols * scale)), max(1, round(rows * scale)))
    patch = np.asarray(template.convert("RGB").resize(size, Image.Resampling.LANCZOS), np.uint8)
    x0, y0 = (round(v) for v in geometry.atlas_offset)
    sx0, sy0, x0, y0 = max(0, -x0), max(0, -y0), max(0, x0), max(0, y0)
    width, height = geometry.size
    patch = patch[sy0 : sy0 + height - y0, sx0 : sx0 + width - x0]
    if patch.size == 0:
        return
    window = canvas[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]]
    lit = (patch[..., 0] | patch[..., 1] | patch[..., 2]) > 0
    window[lit] = (window[lit] * (1.0 - opacity) + patch[lit] * opacity).astype(np.uint8)


def _to_screen(canvas: np.ndarray, box: Box, long_edge: int) -> tuple[np.ndarray, float]:
    """*canvas* cropped to *box* and sized to *long_edge*: ``(rgb, canvas px -> output px)``."""
    x0, y0, x1, y1 = box
    cropped = canvas[y0:y1, x0:x1]
    image = resize_long_edge(Image.fromarray(cropped, mode="RGB"), long_edge)
    return np.asarray(image, dtype=np.uint8).copy(), image.width / float(cropped.shape[1])


def _content_size(canvas_size: tuple[int, int], long_edge: int) -> tuple[int, int]:
    """The size of a whole canvas of *canvas_size* drawn at *long_edge*, never enlarged."""
    width, height = canvas_size
    edge = max(1, min(int(long_edge), max(width, height)))
    if max(width, height) == edge:
        return (width, height)
    scale = edge / float(max(width, height))
    return (max(1, round(width * scale)), max(1, round(height * scale)))


def _detailed_screen(
    ws: Workspace, record: SectionRecord, on: _OnCanvas, box: Box, *, edge: int
) -> tuple[np.ndarray, float] | None:
    """The zoom of *on*'s canvas with the section's pixels from its image file, and how far
    they are enlarged; None when the file cannot be read."""
    screen, _factor = _to_screen(on.pixels, box, edge)
    rows, cols = screen.shape[:2]
    x0, y0, x1, y1 = box
    cx = x0 + (np.arange(cols, dtype=np.float64) + 0.5) * (x1 - x0) / cols - 0.5
    cy = y0 + (np.arange(rows, dtype=np.float64) + 0.5) * (y1 - y0) / rows - 0.5
    grid_x, grid_y = np.meshgrid(cx, cy)
    inverse = np.linalg.inv(_as_3x3(on.on_canvas))
    offset = on.geometry.section_offset
    sx = inverse[0, 0] * grid_x + inverse[0, 1] * grid_y + inverse[0, 2] - offset[0]
    sy = inverse[1, 0] * grid_x + inverse[1, 1] * grid_y + inverse[1, 2] - offset[1]
    found = _file_pixels(ws, record, on, sx, sy)
    if found is None:
        return None
    screen[found.inside] = found.rgb[found.inside]
    return screen, float(found.enlarged)


def _file_pixels(
    ws: Workspace, record: SectionRecord, on: _OnCanvas, x: np.ndarray, y: np.ndarray
) -> native.NativePixels | None:
    """The section's pixels at *x*, *y* of *on*'s shown frame, read from the image file."""
    size = on.shown.size
    turn = orientation_matrix(turned(size, record.rotation_deg), record.rotation_deg, record.flip)
    turned_size = (size[1], size[0]) if int(record.rotation_deg) % 180 else size
    try:
        xy = (x, y) if on.warp is None else warp_source_points(on.warp, size, x, y)
        on_file = AffineTransform(turn).inverse().transform_points(np.stack(xy, axis=-1))
        working = np.asarray(ws.working_size(record.id)[0], dtype=np.float64)
        at = (on_file + 0.5) * working / np.asarray(turned_size, dtype=np.float64) - 0.5
        return native.section_pixels(ws, record, on.look, at[..., 0], at[..., 1])
    except IMAGE_FAILURES:
        logger.warning(
            "zoom of %s: the image file could not be read; drawn from its working copy",
            record.id,
            exc_info=True,
        )
        return None


@dataclass(frozen=True)
class _Outlines:
    """The atlas lines one placement draws, in atlas-native pixels: every region's at the
    look's depth (none without ``borders``) and the highlighted regions'."""

    atlas: list[np.ndarray]
    highlighted: list[np.ndarray]
    regions: tuple[str, ...]
    sides_note: str


def _outlines(
    ws: Workspace,
    look: OverlayRequest,
    planes: AtlasPlanes,
    geometry: CanvasGeometry,
    matrix: np.ndarray,
) -> _Outlines:
    drawn = BORDERS in atlas_channels(ws, look.atlas_layers) and not look.highlight_only
    atlas = (
        region_outlines(
            planes.atlas,
            float(planes.position_mm),
            depth=look.depth,
            plane=planes.plane,
            pitch_deg=float(planes.pitch_deg),
            yaw_deg=float(planes.yaw_deg),
        )
        if drawn
        else []
    )
    regions = highlighted(ws, look.highlight)
    if not regions:
        return _Outlines(atlas, [], (), "")
    linear = _as_3x3(matrix)[:2, :2]
    sides = regions.sides_on(planes, np.linalg.inv(linear) * geometry.atlas_scale)
    mirrored = sides is not None and sides.halves is not None and np.linalg.det(linear) < 0
    note = " (the picture's halves; this placement mirrors the section)" if mirrored else ""
    polys = region_polys(geometry.annotation, regions, sides)
    return _Outlines(atlas, polys, tuple(regions.names), note)


def _content_frame(
    record: SectionRecord, planes: AtlasPlanes, on: _OnCanvas, shown: _Screen
) -> Frame:
    """Where the pixels of the content *shown* cut from the canvas *on* sit on the atlas plane
    and on the section."""
    box, factor, geometry = shown.box, shown.factor, on.geometry
    deformation = None if on.warp is None else record.deformation
    size = (shown.pixels.shape[1], shown.pixels.shape[0])
    bx, by = box[0], box[1]
    ox, oy = geometry.atlas_offset
    scale = geometry.atlas_scale
    step = 1.0 / (factor * scale)
    to_native = np.array(
        [[step, 0.0, (bx - ox) / scale], [0.0, step, (by - oy) / scale], [0.0, 0.0, 1.0]]
    )
    rows, cols = geometry.annotation.shape[:2]
    atlas_view = AtlasView(
        planes.plane,
        SlicePlane(float(planes.position_mm), float(planes.pitch_deg), float(planes.yaw_deg)),
        Grid.grid((size[1], size[0]), to_native),
        (int(cols), int(rows)),
        record.id,
    )
    canvas_to_content = np.array(
        [[factor, 0.0, -bx * factor], [0.0, factor, -by * factor], [0.0, 0.0, 1.0]]
    )
    placed = canvas_to_content @ (_shift(geometry.section_offset) @ _as_3x3(on.matrix))
    section_part = section_view(
        record.id,
        record.rotation_deg,
        record.flip,
        size,
        np.linalg.inv(placed),
        on.shown.size,
        None if deformation is None else deformation.key or "",
    )
    return Frame(size, (0, 0), atlas_view, section_part)


@dataclass(frozen=True)
class StoredPlacement:
    """*record*'s working frame *section* at *um_per_px* (calibrated from *source*) and the 2x3
    *matrix* of its stored in-plane transform on it, of *kind* (``identity`` without one)."""

    record: SectionRecord
    section: Image.Image
    um_per_px: float
    source: str
    matrix: np.ndarray
    kind: str


def stored_placement(ws: Workspace, state: Stack, record: SectionRecord) -> StoredPlacement:
    """*record* placed by its stored in-plane transform on its working frame."""
    from langslice.core.geometry.linear_placement import grid_to_plane

    section = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, source = calibrate(state, ws, record, section)
    transform = record.transform
    kind = "stored" if transform is None else transform.kind or "stored"
    matrix = np.eye(3)[:2]
    if transform is not None and transform.params is not None and len(transform.params) == 6:
        matrix = denormalized_affine(transform.params, section.size)
    elif transform is None or transform.fraction_to_plane_mm is None:
        kind = "identity"
    else:
        planes = AtlasPlanes.at(
            ws.atlas, state.plane, record.position_mm, record.pitch_deg, record.yaw_deg
        )
        frame = canvas_geometry(section.size, um_per_px, planes).plane_to_section_frame()
        to_plane = grid_to_plane(transform.fraction_to_plane_mm, section.size, planes)
        matrix = (frame @ to_plane)[:2]
    return StoredPlacement(record, section, um_per_px, source, matrix, kind)


def _background(image: Image.Image) -> tuple[int, int, int]:
    """The median colour of *image*'s edge pixels, which fills the canvas around it."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    edges = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    red, green, blue = (int(v) for v in np.median(edges, axis=0))
    return (red, green, blue)


@dataclass(frozen=True)
class _OnCanvas:
    """A section on its millimetre-true canvas *pixels*: *shown* the frame drawn (warped and
    cropped back to its size) in *look*, *matrix* its placement on that frame and *on_canvas* on
    the canvas; *window* a zoom's fractions of the unzoomed picture."""

    shown: Image.Image
    look: SectionLook
    matrix: np.ndarray
    geometry: CanvasGeometry
    on_canvas: np.ndarray
    pixels: np.ndarray
    window: tuple[float, ...]
    warp: DeformableRecord | None


def _section_canvas(
    ws: Workspace,
    placed: StoredPlacement,
    look: OverlayRequest,
    planes: AtlasPlanes,
    *,
    zoom_px: tuple[float, ...],
    warp: DeformableRecord | None,
) -> _OnCanvas:
    """*placed* drawn on its canvas at the detail a zoom by *zoom_px* needs, warped by *warp*."""
    record, edge = placed.record, look.edge
    seen = section_look(ws, record, look.images)

    def render(span: float) -> tuple[Image.Image, float, tuple[float, float]]:
        render_edge = math.ceil(edge / span)
        if render_edge > PREVIEW_LONG_EDGE:
            render_edge = min(render_edge, max(ws.working_size(record.id)[0]))
        frame, um_per_px = placed.section, placed.um_per_px
        return shown_section(ws, record, frame, um_per_px, seen, long_edge=render_edge)

    window: tuple[float, ...] = ()
    if zoom_px:
        whole = render(1.0)
        unzoomed = canvas_geometry(whole[0].size, whole[1], planes)
        window = zoom_fractions(zoom_px, _content_size(unzoomed.size, edge))
    span = 1.0
    if window:
        span = min(max(window[2] - window[0], 1e-3), max(window[3] - window[1], 1e-3), 1.0)
    shown, shown_um, (fx, fy) = render(span)
    matrix = placed.matrix
    if shown is not placed.section:
        matrix = rescale_section_matrix(matrix, fx, fy)
    fill = _background(shown)
    pasted, padding = shown, (0, 0)
    if warp is not None:
        margin = warp_padding(warp, shown.size)
        pasted = warp_section_image(shown, warp, margin, fill)
        padding = margin[:2]
        shown = pasted.crop(
            (margin[0], margin[1], margin[0] + shown.width, margin[1] + shown.height)
        )
    geometry = canvas_geometry(shown.size, shown_um, planes)
    offset = (float(geometry.section_offset[0]), float(geometry.section_offset[1]))
    on_canvas = (_shift(offset) @ _as_3x3(matrix) @ _shift((-offset[0], -offset[1])))[:2]
    pixels = cv2.warpAffine(
        np.asarray(pasted.convert("RGB"), dtype=np.uint8),
        (_as_3x3(on_canvas) @ _shift((offset[0] - padding[0], offset[1] - padding[1])))[:2],
        geometry.size,
        flags=cv2.INTER_LINEAR,
        borderValue=fill,
    )
    return _OnCanvas(shown, seen, matrix, geometry, on_canvas, pixels, window, warp)


def _section_words(ws: Workspace, record: SectionRecord, look: OverlayRequest, label: str) -> str:
    """How an overlay's caption names the section, its images and the atlas under it."""
    under = ""
    if atlas_images_of(ws, look.atlas_layers) and look.atlas_opacity > 0:
        under = f"  atlas {atlas_name(ws, look.atlas_layers)} under at {look.atlas_opacity:g}"
    names, image = shown_images(ws, record, look.images)
    words = f"{label or record.id}  [{'raw ' + colour_words(names) if names else image}]{under}"
    return words + ("  uncalibrated" if ws.calibration(record.id)[0] is None else "")


def _blend_zoomed(
    screen: np.ndarray, plate: np.ndarray, box: Box, content: int, opacity: float
) -> None:
    """The atlas image *plate* of the canvas blended on the zoomed *screen* at *opacity*."""
    atlas_screen, _factor = _to_screen(plate, box, content)
    x0, y0, x1, y1 = box
    plate_lit = np.asarray(plate[y0:y1, x0:x1].max(axis=2) > 0, dtype=np.uint8)
    size = (screen.shape[1], screen.shape[0])
    lit = cv2.resize(plate_lit, size, interpolation=cv2.INTER_NEAREST) > 0
    screen[lit] = (screen[lit] * (1.0 - opacity) + atlas_screen[lit] * opacity).astype(np.uint8)


@dataclass(frozen=True)
class _Screen:
    """An overlay's content: *pixels* the canvas within *box* at *factor* output pixels a canvas
    pixel (*um_per_px*), *content* on its long edge; on a zoom (*zoomed*) the section from its
    image file, file pixels enlarged *from_file* times."""

    pixels: np.ndarray
    box: Box
    factor: float
    um_per_px: float
    from_file: float | None
    zoomed: bool
    content: int
    reach: Placing

    def cased(self, lines: list[np.ndarray], width: float) -> tuple[np.ndarray, np.ndarray]:
        """The atlas-native *lines* *width* wide on the content, and their casing."""
        return cased_coverage(self.pixels.shape[:2], lines, width, self.reach)


def _screen(
    ws: Workspace,
    placed: StoredPlacement,
    on: _OnCanvas,
    drawn: np.ndarray,
    look: OverlayRequest,
    *,
    mode: Literal["overlay", "template"],
    plate: Callable[[], np.ndarray],
) -> _Screen:
    """The canvas *drawn* cut to *on*'s zoom and sized to the look's edge; an overlay's zoom
    reads the section from its image file, the atlas image (*plate*) blended on it."""
    geometry = on.geometry
    box = zoom_box(on.window, geometry.size)
    zoomed = box != (0, 0, geometry.size[0], geometry.size[1])
    content = max(1, look.edge if zoomed else min(look.edge, max(box[2] - box[0], box[3] - box[1])))
    pixels, factor = _to_screen(drawn, box, content)
    from_file: float | None = None
    if on.window and zoomed and mode == "overlay":
        found = _detailed_screen(ws, placed.record, on, box, edge=content)
        opacity = float(np.clip(look.atlas_opacity, 0.0, 1.0))
        if found is not None:
            pixels, from_file = found
            if opacity > 0.0:
                _blend_zoomed(pixels, plate(), box, content, opacity)
    reach = Placing(geometry.atlas_scale, geometry.atlas_offset, (box[0], box[1]), factor)
    view_um = geometry.um_per_px / factor
    return _Screen(pixels, box, factor, view_um, from_file, zoomed, content, reach)


def _line_colour(
    look: OverlayRequest, drawn: np.ndarray, outlines: _Outlines, geometry: CanvasGeometry
) -> str | None:
    """The colour the atlas lines are drawn in on *drawn*; None when none are drawn."""
    lines = [*outlines.atlas, *outlines.highlighted]
    if not lines:
        return None
    at = Placing(geometry.atlas_scale, geometry.atlas_offset)
    thick = max(float(look.border_thickness), 1.0)
    coverage = line_coverage(drawn.shape[:2], lines, thick, at)
    return border_core(look.border_color, np.asarray(drawn), coverage)


def _caption_text(
    placed: StoredPlacement,
    on: _OnCanvas,
    shown: _Screen,
    head: str,
    outlines: _Outlines,
    *,
    mode: Literal["overlay", "template"],
    zoom_px: tuple[float, ...],
) -> str:
    """An overlay's caption: what is drawn where, at what scale, from which pixels."""
    record, factor, canvas_um = placed.record, shown.factor, on.geometry.um_per_px
    matrix_label = transform_words(record, placed.kind, warp=on.warp is not None)
    text = (
        f"{head} @ {float(record.position_mm):.3f} mm  pitch {record.pitch_deg:.2f} "
        f"yaw {record.yaw_deg:.2f}\n{matrix_label}  canvas {canvas_um:.2f} um/px"
    ).strip()
    if mode != "overlay" or shown.zoomed or abs(float(factor) - 1.0) > 0.02:
        where = f"  zoom {[round(float(v)) for v in zoom_px]} px" if zoom_px else ""
        text += f"\n{mode}{where}  view {shown.um_per_px:.2f} um/px"
        if shown.from_file is not None:
            text += "  section from its image file" + (
                f" (file pixels enlarged x{shown.from_file:.1f})" if shown.from_file > 1.05 else ""
            )
        elif factor > 1.05:
            text += f" (canvas pixels enlarged x{factor:.1f})"
    if outlines.regions:
        text += "  regions " + ",".join(outlines.regions) + outlines.sides_note
    return text


def canvas_layers(
    ws: Workspace,
    state: Stack,
    placed: StoredPlacement,
    look: OverlayRequest,
    *,
    mode: Literal["overlay", "template"] = "overlay",
    zoom_px: tuple[float, ...] = (),
    label: str = "",
    warp: DeformableRecord | None = None,
) -> PlacementLayers:
    """*placed* on a millimetre-true canvas: ``overlay`` (atlas lines over the section, the
    atlas image under it) or ``template`` (the atlas image and its lines alone). *zoom_px* is a
    window in pixels of the unzoomed picture, magnified up to the file's pixels; *warp* warps the
    section; *label* names it in the caption."""
    record = placed.record
    position = float(record.position_mm)
    planes = AtlasPlanes.at(ws.atlas, state.plane, position, record.pitch_deg, record.yaw_deg)
    on = _section_canvas(ws, placed, look, planes, zoom_px=zoom_px, warp=warp)
    geometry = on.geometry
    outlines = _outlines(ws, look, planes, geometry, on.matrix)
    opacity = float(np.clip(look.atlas_opacity, 0.0, 1.0))
    atlas_picture = None
    if mode == "template" or opacity > 0.0:
        channels = atlas_channels(ws, look.atlas_layers)
        atlas_picture = atlas_image_picture(ws, state, channels, position, record.angles)

    def template_canvas() -> np.ndarray:
        plate = np.zeros_like(on.pixels)
        _blend_template(plate, planes, geometry, 1.0, atlas_picture)
        return plate

    if mode == "template":
        head, drawn = f"atlas {atlas_name(ws, look.atlas_layers)}", template_canvas()
    else:
        head, drawn = _section_words(ws, record, look, label), on.pixels
        if opacity > 0.0:
            drawn = on.pixels.copy()
            _blend_template(drawn, planes, geometry, opacity, atlas_picture)
    shown = _screen(ws, placed, on, drawn, look, mode=mode, plate=template_canvas)
    line_width = float(look.border_thickness)
    borders, borders_casing = shown.cased(outlines.atlas, line_width)
    emphasised, emphasised_casing = shown.cased(outlines.highlighted, line_width * HIGHLIGHT_WIDTH)
    text = _caption_text(placed, on, shown, head, outlines, mode=mode, zoom_px=zoom_px)
    return PlacementLayers(
        section=Image.fromarray(shown.pixels, mode="RGB"),
        borders=borders,
        borders_casing=borders_casing,
        highlighted=emphasised,
        highlighted_casing=emphasised_casing,
        context_alpha=REGION_CONTEXT_ALPHA if outlines.regions else 1.0,
        frame=_content_frame(record, planes, on, shown),
        geometry=geometry,
        highlighted_lines=tuple(outlines.highlighted),
        border_color=_line_colour(look, drawn, outlines, geometry),
        um_per_px=shown.um_per_px,
        from_file=shown.from_file,
        scale_bar=scale_bar(shown.pixels.shape[:2], shown.um_per_px, is_dark_background(on.shown)),
        caption=text,
        caption_width=shown.content if shown.zoomed else 0,
        warp=None if record.deformation is None else warp,
    )


def transform_words(
    section: SectionRecord, kind: str, *, warp: bool = False, index: bool = False
) -> str:
    """The placement a picture of *section* is drawn under, for its caption."""
    words = f"{kind} transform"
    held = None if kind == "identity" or section.transform is None else section.transform.physical
    if held is not None:
        rot, sx, sy = held.rotation_deg, held.scale_x, held.scale_y
        tx, ty = held.translate_x_mm, held.translate_y_mm
        if None not in (rot, sx, sy, tx, ty):
            parts = [f"rot {rot:.1f}", f"scale {sx:.3f}/{sy:.3f}"]
            parts += [f"shift {tx:+.2f}/{ty:+.2f} mm"]
            parts += [f"shear {held.shear:+.3f}"] if held.shear else []
            words += f" ({', '.join(parts)})" if index else " " + "  ".join(parts)
    return words + (" + deformation" if warp else "")


def current_warp(
    store: RecordStore, state: Stack, section: SectionRecord
) -> DeformableRecord | None:
    """The section's applied deformation record from *store*, or None."""
    if section.deformation is None:
        return None
    try:
        return store.current(state, section)
    except (RefusedError, *IMAGE_FAILURES):
        logger.warning("Deformation record unreadable for %s", section.id, exc_info=True)
        return None


@dataclass(frozen=True)
class OverlayFacts:
    """What an overlay's caption says of how it was drawn."""

    uncalibrated: bool
    transform_words: str
    deformation: Literal["drawn", "not_drawable", "none"]


def placement_layers(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    look: OverlayRequest,
    *,
    zoom_px: tuple[float, ...] = (),
    store: RecordStore | None = None,
) -> tuple[PlacementLayers, OverlayFacts]:
    """*record*'s overlay layers under its stored transform and, unless *look*'s ``warp`` is
    ``none``, its applied deformation from *store*; and the facts its caption says."""
    placed = stored_placement(ws, state, record)
    turns = (f" turned {record.rotation_deg}" if record.rotation_deg else "") + (
        " flipped" if record.flip else ""
    )
    applied = look.warp == "applied"
    warp = current_warp(store, state, record) if store is not None and applied else None
    label = f"{record.id}{turns} vs atlas {record.position_mm:.2f} mm"
    layers = canvas_layers(ws, state, placed, look, zoom_px=zoom_px, label=label, warp=warp)
    drawn = "drawn" if warp is not None else "none"
    if warp is None and record.deformation and applied:
        drawn = "not_drawable"
    words = transform_words(record, placed.kind, index=True)
    return layers, OverlayFacts(placed.source == "uncalibrated", words, drawn)
