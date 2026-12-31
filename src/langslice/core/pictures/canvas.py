"""The physical canvas: a section and its atlas section at true scale, drawn."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.borders import (
    HIGHLIGHT_WIDTH,
    atlas_um_per_px,
    is_dark_background,
    region_outlines,
)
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
from langslice.core.pictures.atlas_plane import template_picture
from langslice.core.pictures.captions import ScaleBar, caption, scale_bar
from langslice.core.pictures.frame import AtlasView, Frame, section_view
from langslice.core.pictures.lines import (
    REGION_CONTEXT_ALPHA,
    border_words,
    cased_coverage,
    lay_cased,
    line_coverage,
    region_polys,
    resolve_border_color,
    zoom_box,
)
from langslice.core.pictures.panels import atlas_image_picture
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import (
    BORDERS,
    OverlayRequest,
    atlas_channels,
    atlas_images_of,
    atlas_name,
    drawn_edge,
    highlighted,
    section_look,
    shown_images,
    zoom_fractions,
)
from langslice.core.refusal import RefusedError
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
    from langslice.core.sections.native import NativePixels
    from langslice.core.stack.record_store import RecordStore

WORKING_MARGIN = 0.12

SectionDetail = Callable[[np.ndarray, np.ndarray], "NativePixels | None"]


@dataclass(frozen=True)
class CanvasGeometry:
    """Where the section and the atlas sit on one millimetre-true canvas.

    The canvas is the section's frame, grown symmetrically when the atlas anatomy at true scale
    would not fit, so both frames share a centre.
    """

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
    """Place the atlas section *planes* cuts on a section's frame at true physical scale (``atlas
    um/px / canvas um/px``, never fitted).

    The atlas anatomy is centred on the canvas centre, and the canvas grows to hold the larger of
    section and anatomy plus *margin* of black on every side.
    """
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


ViewMode = Literal["overlay", "section", "template"]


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
    """``(y, x, clipped patch)`` for pasting *patch* at *offset* on *shape*."""
    x0, y0 = (int(round(v)) for v in offset)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0, y0 = max(0, x0), max(0, y0)
    height, width = shape
    return y0, x0, patch[sy0 : sy0 + height - y0, sx0 : sx0 + width - x0]


def _template_patch(
    planes: AtlasPlanes, geometry: CanvasGeometry, picture: Image.Image | None
) -> tuple[int, int, np.ndarray]:
    """The atlas image (*picture*, else the template on *planes*) resized to the canvas's scale,
    ready to paste."""
    template = picture if picture is not None else template_picture(planes)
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
    planes: AtlasPlanes,
    geometry: CanvasGeometry,
    opacity: float,
    picture: Image.Image | None,
) -> None:
    """Blend the atlas image under the outlines, at the same placement."""
    y0, x0, patch = _template_patch(planes, geometry, picture)
    if patch.size == 0:
        return
    window = canvas[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]]
    lit = (patch[..., 0] | patch[..., 1] | patch[..., 2]) > 0
    window[lit] = (window[lit] * (1.0 - opacity) + patch[lit] * opacity).astype(np.uint8)


def _to_screen(
    canvas: np.ndarray, box: tuple[int, int, int, int], long_edge: int | None
) -> tuple[np.ndarray, float]:
    """Crop to *box* then resize, returning ``(rgb, canvas px -> output px)``."""
    x0, y0, x1, y1 = box
    cropped = canvas[y0:y1, x0:x1]
    image = Image.fromarray(cropped, mode="RGB")
    factor = 1.0
    if long_edge is not None:
        image = resize_long_edge(image, long_edge)
        factor = image.width / float(cropped.shape[1])
    return np.asarray(image, dtype=np.uint8).copy(), factor


@dataclass(frozen=True)
class PlacementLayers:
    """A placement picture as layers, before anything is burned into it.

    *section* is the section on the canvas (atlas image under it at the asked opacity, an applied
    warp in it), cropped and sized to the content: RGB, no atlas border, scale bar or caption. The
    atlas borders are float32 [0, 1] coverage arrays on that grid: *borders* the context lines and
    *highlighted* the highlighted outlines, at *line_width* (highlighted ones
    :data:`~langslice.core.atlas.borders.HIGHLIGHT_WIDTH` times as thick); *borders_casing* and
    *highlighted_casing* the same lines :data:`~langslice.core.pictures.lines.CASING_PX` wider
    each side. :func:`compose_view` lays them cased in *border_color* (None when no line is
    drawn), the context ones at *context_alpha*.
    *frame* is where the content's pixels are, *geometry* the canvas it was cut from, *lines* and
    *highlighted_lines* the atlas outlines drawn. *from_file* is how many content pixels one file
    pixel spans (a zoom read from the image file); *warp* the deformation drawn and *deformation*
    its key. *scale_bar* is where the bar is drawn (None when it does not fit); *caption* the
    words under the picture, at least *caption_width* wide.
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
        """How the drawn lines are worded in a caption; empty when none are drawn."""
        return border_words(self.border_color) if self.border_color else ""

    @property
    def coverage(self) -> np.ndarray:
        """Every drawn atlas line's coverage at full strength."""
        return np.maximum(self.borders, self.highlighted)


def _content_size(canvas_size: tuple[int, int], long_edge: int) -> tuple[int, int]:
    """The ``(width, height)`` of the whole canvas of *canvas_size* drawn at *long_edge*, no
    larger than the canvas."""
    width, height = canvas_size
    edge = max(1, min(int(long_edge), max(width, height)))
    if max(width, height) == edge:
        return (width, height)
    scale = edge / float(max(width, height))
    return (max(1, round(width * scale)), max(1, round(height * scale)))


def compose_view(layers: PlacementLayers) -> Image.Image:
    """The finished picture of *layers*: cased atlas borders, scale bar, then caption band."""
    image = layers.section.convert("RGB").copy()
    core = layers.border_color
    if core is not None:
        pixels = np.asarray(image, dtype=np.uint8).copy()
        for line, casing, alpha in (
            (layers.borders, layers.borders_casing, layers.context_alpha),
            (layers.highlighted, layers.highlighted_casing, 1.0),
        ):
            if line.any():
                lay_cased(pixels, core, line=line, casing=casing, alpha=alpha)
        image = Image.fromarray(pixels, mode="RGB")
    if layers.scale_bar is not None:
        layers.scale_bar.paint(image, layers.frame)
    return caption(image, layers.caption, min_width=layers.caption_width)


def affine_parameter_words(params: Mapping[str, Any], sep: str = "  ") -> str:
    """An in-plane transform's affine parameters for a caption (``rot 0.3  scale 0.990/1.086  shift
    ...``)."""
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
    """The zoom of *bare* with the section's pixels from *detail*, and how far they are enlarged."""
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
    screen[found.inside] = found.rgb[found.inside]
    return screen, float(found.enlarged)


def _blend_screen(
    screen: np.ndarray,
    plate: np.ndarray,
    box: tuple[int, int, int, int],
    edge: int | None,
    opacity: float,
) -> None:
    """The atlas image *plate* blended under *screen* at *opacity*."""
    shown, _factor = _to_screen(plate, box, edge)
    x0, y0, x1, y1 = box
    lit = (plate[y0:y1, x0:x1].max(axis=2) > 0).astype(np.uint8)
    lit = cv2.resize(lit, (screen.shape[1], screen.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    screen[lit] = (screen[lit] * (1.0 - opacity) + shown[lit] * opacity).astype(np.uint8)


logger = logging.getLogger(__name__)

AFFINE_PARAMETER_KEYS = ("rotation_deg", "scale_x", "scale_y", "translate_x_mm", "translate_y_mm")


def canvas_label(label: str, look: OverlayRequest, ws: Workspace, record: SectionRecord) -> str:
    """A physical picture's caption head: what of the section, and any atlas image under it."""
    under = ""
    opacity = look.atlas_opacity
    if atlas_images_of(ws, look.atlas_layers) and opacity > 0:
        under = f"  atlas {atlas_name(ws, look.atlas_layers)} under at {opacity:g}"
    names, image = shown_images(ws, record, look.images)
    shown = "raw " + colour_words(names) if names else image
    return f"{label}  [{shown}]{under}"


def _shown_render(
    ws: Workspace,
    record: SectionRecord,
    section: Image.Image,
    um_per_px: float,
    look: OverlayRequest,
    edge: int,
    span: float,
) -> tuple[Image.Image, float, tuple[float, float]]:
    """The render a window spanning *span* of the canvas is drawn from."""
    render_edge = int(math.ceil(edge / span))
    if render_edge > PREVIEW_LONG_EDGE:
        render_edge = min(render_edge, max(ws.working_size(record.id)[0]))
    return shown_section(
        ws,
        record,
        section,
        um_per_px,
        section_look(ws, record, look.images),
        long_edge=render_edge,
    )


def canvas_layers(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    section: Image.Image,
    um_per_px: float,
    position: float,
    matrix: np.ndarray,
    look: OverlayRequest,
    *,
    mode: ViewMode = "overlay",
    zoom_px: tuple[float, ...] = (),
    label: str = "",
    matrix_label: str = "fitted matrix",
    warp_record: DeformableRecord | None = None,
) -> PlacementLayers:
    """The alignment screen of one section at one placement, in *mode*.

    *section* is the working frame the 2x3 *matrix* (the in-plane transform) is computed on; the
    picture is drawn in physical *mode* from the render *look* asks for, large enough that the
    picture, zoom included, comes out at its long edge unless the working copy has fewer pixels.
    *zoom_px* is the window in pixels of the unzoomed picture (empty: the whole). *warp_record*
    resamples the section into its placed-atlas frame first, so the picture shows linear placement
    plus deformation.

    Every view is built on the same millimetre-true canvas and crop, so a number read off one is the
    number on the others:

    * ``overlay``: the warped section with the atlas region outlines, and the atlas image blended
      under them at *look*'s atlas opacity.
    * ``section``: the warped section alone, no lines.
    * ``template``: the atlas image alone; the atlas lines are drawn when *look* has borders.

    The crop happens before sizing, so a zoom is real magnification up to the canvas's own pixels.
    *look*'s outlines (``all`` or ``none``) pick which atlas lines are drawn, at its ontology depth;
    its border colour is "black", "white" or :data:`AUTO_BORDER_COLOR`, its thickness 0.25..8 output
    pixels, unchanged by zoom or resolution. *look*'s regions are drawn at full strength and
    :data:`~langslice.core.atlas.borders.HIGHLIGHT_WIDTH` times as thick in every mode, the outlines
    then at :data:`REGION_CONTEXT_ALPHA`. *matrix_label* names the matrix in the caption.
    """
    edge = drawn_edge(look)
    planes = AtlasPlanes.at(ws.atlas, state.plane, position, record.pitch_deg, record.yaw_deg)
    window: list[float] = []
    if zoom_px:
        whole, whole_um, _ = _shown_render(ws, record, section, um_per_px, look, edge, 1.0)
        unzoomed = canvas_geometry(whole.size, whole_um, planes)
        window = list(zoom_fractions(zoom_px, _content_size(unzoomed.size, edge)))
    span = (
        min(max(window[2] - window[0], 1e-3), max(window[3] - window[1], 1e-3), 1.0)
        if window
        else 1.0
    )
    shown, shown_um, (fx, fy) = _shown_render(ws, record, section, um_per_px, look, edge, span)
    if shown is not section:
        matrix = rescale_section_matrix(matrix, fx, fy)
    detail = (
        _file_detail(ws, record, section_look(ws, record, look.images), shown.size, warp_record)
        if window
        else None
    )
    fill = _background_color(shown)
    pasted, padding = shown, (0, 0)
    if warp_record is not None:
        from langslice.core.geometry.warp_fields import warp_padding, warp_section_image

        margin = warp_padding(warp_record, shown.size)
        pasted = warp_section_image(shown, warp_record, margin, fill)
        padding = margin[:2]
        shown = pasted.crop(
            (margin[0], margin[1], margin[0] + shown.width, margin[1] + shown.height)
        )
    label = canvas_label(label or record.id, look, ws, record) + (
        "  uncalibrated" if ws.calibration(record.id)[0] is None else ""
    )
    geometry = canvas_geometry(shown.size, shown_um, planes)
    offset = (float(geometry.section_offset[0]), float(geometry.section_offset[1]))
    on_canvas = (_shift(offset) @ _as_3x3(matrix) @ _shift((-offset[0], -offset[1])))[:2]
    pasted_at = (offset[0] - padding[0], offset[1] - padding[1])
    warped = cv2.warpAffine(
        np.asarray(pasted.convert("RGB"), dtype=np.uint8),
        (_as_3x3(on_canvas) @ _shift(pasted_at))[:2],
        geometry.size,
        flags=cv2.INTER_LINEAR,
        borderValue=fill,
    )
    outlines = _Outlines.of(ws, look, planes, geometry, matrix)
    channels = atlas_channels(ws, look.atlas_layers)
    atlas_picture = atlas_image_picture(ws, state, channels, position, angles=record.angles)
    box = zoom_box(window, geometry.size)
    zoomed = box != (0, 0, geometry.size[0], geometry.size[1])
    bare = warped.copy() if detail is not None and zoomed and mode != "template" else None
    opacity = float(np.clip(look.atlas_opacity, 0.0, 1.0))

    def template_canvas() -> np.ndarray:
        plate = np.zeros_like(warped)
        _blend_template(plate, planes, geometry, 1.0, atlas_picture)
        return plate

    match mode:
        case "section":
            drawn, head, context = warped, label, []
        case "template":
            head = f"atlas {atlas_name(ws, look.atlas_layers)}"
            drawn, context = template_canvas(), outlines.atlas
        case "overlay":
            if opacity > 0.0:
                _blend_template(warped, planes, geometry, opacity, atlas_picture)
            drawn, head, context = warped, label, outlines.atlas
    drawn_polys = [*context, *outlines.highlighted]
    coverage = (
        line_coverage(
            drawn.shape[:2],
            drawn_polys,
            thickness=max(float(look.border_thickness), 1.0),
            scale=geometry.atlas_scale,
            offset=geometry.atlas_offset,
        )
        if drawn_polys
        else None
    )
    line_color, line_width = resolve_border_color(
        look.border_color, look.border_thickness, rgb=np.asarray(drawn), coverage=coverage
    )
    content = max(1, int(edge) if zoomed else min(int(edge), max(box[2] - box[0], box[3] - box[1])))
    screen, factor = _to_screen(drawn, box, content)
    from_file: float | None = None
    if bare is not None and detail is not None:
        found = _detailed_screen(bare, box, content, on_canvas, geometry.section_offset, detail)
        if found is not None:
            screen, from_file = found
            if mode == "overlay" and opacity > 0.0:
                _blend_screen(screen, template_canvas(), box, content, opacity)
    shape = screen.shape[:2]
    reach = {
        "scale": geometry.atlas_scale,
        "offset": geometry.atlas_offset,
        "origin": box[:2],
        "factor": factor,
    }
    borders, borders_casing = cased_coverage(shape, context, thickness=line_width, **reach)
    emphasised, emphasised_casing = cased_coverage(
        shape, outlines.highlighted, thickness=line_width * HIGHLIGHT_WIDTH, **reach
    )
    view_um = geometry.um_per_px / factor
    text = (
        f"{head} @ {position:.3f} mm  pitch {record.pitch_deg:.2f} yaw {record.yaw_deg:.2f}\n"
        f"{matrix_label}  canvas {geometry.um_per_px:.2f} um/px"
    ).strip()
    if mode != "overlay" or zoomed or abs(float(factor) - 1.0) > 0.02:
        where = f"  zoom {[round(float(v)) for v in zoom_px]} px" if zoom_px else ""
        text += f"\n{mode}{where}  view {view_um:.2f} um/px"
        if from_file is not None:
            text += "  section from its image file" + (
                f" (file pixels enlarged x{from_file:.1f})" if from_file > 1.05 else ""
            )
        elif factor > 1.05:
            text += f" (canvas pixels enlarged x{factor:.1f})"
    if outlines.regions:
        text += "  regions " + ",".join(outlines.regions) + outlines.sides_note
    layers = PlacementLayers(
        section=Image.fromarray(screen, mode="RGB"),
        borders=borders,
        borders_casing=borders_casing,
        highlighted=emphasised,
        highlighted_casing=emphasised_casing,
        context_alpha=REGION_CONTEXT_ALPHA if outlines.regions else 1.0,
        frame=_content_frame(
            record, planes, geometry, (box, factor, (shape[1], shape[0])), matrix, shown.size
        ),
        geometry=geometry,
        lines=tuple(context),
        highlighted_lines=tuple(outlines.highlighted),
        line_width=float(line_width),
        border_color=line_color if drawn_polys else None,
        um_per_px=view_um,
        from_file=from_file,
        scale_bar=scale_bar(shape, view_um, is_dark_background(shown)),
        caption=text,
        caption_width=content if zoomed else 0,
    )
    if warp_record is None or record.deformation is None:
        return layers
    view = layers.frame.section
    assert view is not None
    return replace(
        layers,
        frame=replace(layers.frame, section=replace(view, warp_key=record.deformation.key or "")),
        warp=warp_record,
        deformation=record.deformation.key,
    )


@dataclass(frozen=True)
class _Outlines:
    """The atlas lines one placement draws: *atlas* every region's outline at the look's depth
    (none when it draws no borders), *highlighted* its regions', in atlas-native pixels."""

    atlas: list[np.ndarray]
    highlighted: list[np.ndarray]
    regions: tuple[str, ...]
    sides_note: str

    @classmethod
    def of(
        cls,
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
            return cls(atlas, [], (), "")
        linear = _as_3x3(matrix)[:2, :2]
        sides = regions.sides_on(planes, np.linalg.inv(linear) * geometry.atlas_scale)
        mirrored = sides is not None and sides.halves is not None and np.linalg.det(linear) < 0
        note = " (the picture's halves; this placement mirrors the section)" if mirrored else ""
        return cls(
            atlas, region_polys(geometry.annotation, regions, sides), tuple(regions.names), note
        )


def _content_frame(
    record: SectionRecord,
    planes: AtlasPlanes,
    geometry: CanvasGeometry,
    cut: tuple[tuple[int, int, int, int], float, tuple[int, int]],
    matrix: np.ndarray,
    shown_size: tuple[int, int],
) -> Frame:
    """Where the pixels of the content *cut* from the canvas (its box, the factor it is scaled
    by and its size) sit on the atlas plane and on the section drawn by *matrix* from
    *shown_size*."""
    box, factor, size = cut
    bx, by = box[0], box[1]
    ox, oy = geometry.atlas_offset
    scale = geometry.atlas_scale
    step = 1.0 / (factor * scale)
    to_native = np.array(
        [[step, 0.0, (bx - ox) / scale], [0.0, step, (by - oy) / scale], [0.0, 0.0, 1.0]]
    )
    rows, cols = geometry.annotation.shape[:2]
    width, height = size
    atlas_view = AtlasView(
        planes.plane,
        SlicePlane(float(planes.position_mm), float(planes.pitch_deg), float(planes.yaw_deg)),
        Grid.grid((height, width), to_native),
        (int(cols), int(rows)),
        record.id,
    )
    canvas_to_content = np.array(
        [[factor, 0.0, -bx * factor], [0.0, factor, -by * factor], [0.0, 0.0, 1.0]]
    )
    placed = canvas_to_content @ (_shift(geometry.section_offset) @ _as_3x3(matrix))
    section_part = section_view(
        record.id, record.rotation_deg, record.flip, size, np.linalg.inv(placed), shown_size
    )
    return Frame(size, (0, 0), atlas_view, section_part)


def compose_canvas(layers: PlacementLayers, mode: str) -> Picture:
    """The captioned picture of *layers* in *mode*, with its frame and borders."""
    section = layers.frame.section
    return Picture(
        compose_view(layers),
        sections=() if section is None else (section.id,),
        mode=mode,
        frame=layers.frame,
        parts={"borders": layers.coverage},
    )


def _file_detail(
    ws: Workspace,
    record: SectionRecord,
    look: SectionLook,
    size: tuple[int, int],
    warp_record: DeformableRecord | None,
) -> SectionDetail:
    """A zoom's section pixels read from the image file, or None when it cannot be read."""
    from langslice.core.sections import native

    def detail(x: np.ndarray, y: np.ndarray) -> NativePixels | None:
        try:
            if warp_record is not None:
                from langslice.core.geometry.warp_fields import warp_source_points

                x, y = warp_source_points(warp_record, size, x, y)
            turn = orientation_matrix(
                turned(size, record.rotation_deg), record.rotation_deg, record.flip
            )
            on_file = AffineTransform(turn).inverse().transform_points(np.stack([x, y], axis=-1))
            ux, uy = on_file[..., 0], on_file[..., 1]
            width, height = (size[1], size[0]) if int(record.rotation_deg) % 180 else size
            working, _factor = ws.working_size(record.id)
            wx = (ux + 0.5) * working[0] / float(width) - 0.5
            wy = (uy + 0.5) * working[1] / float(height) - 0.5
            found = native.section_pixels(ws, record, look, wx, wy)
        except IMAGE_FAILURES:
            logger.warning(
                "zoom of %s: the image file could not be read; drawn from its working copy",
                record.id,
                exc_info=True,
            )
            return None
        return found

    return detail


def transform_words(
    section: SectionRecord, kind: str, *, warp: bool = False, index: bool = False
) -> str:
    """The placement a picture of *section* is drawn under, for its caption."""
    words = f"{kind} transform"
    transform = section.transform
    parameters = {}
    if kind != "identity" and transform is not None and transform.physical is not None:
        parameters = transform.physical.to_json()
    if parameters and all(key in parameters for key in AFFINE_PARAMETER_KEYS):
        words += (
            f" ({affine_parameter_words(parameters, ', ')})"
            if index
            else f" {affine_parameter_words(parameters)}"
        )
    return words + (" + deformation" if warp else "")


def orientation_words(record: SectionRecord) -> str:
    """The section's quarter turn and mirror for a caption, empty when it has neither."""
    words = (f" turned {record.rotation_deg}" if record.rotation_deg else "") + (
        " flipped" if record.flip else ""
    )
    return words


def stored_placement(section: SectionRecord, rendered: Image.Image) -> tuple[np.ndarray, str]:
    """``(2x3 matrix on *rendered*, kind)`` of the section's in-plane transform (identity without
    one)."""
    transform = section.transform
    if transform is not None and len(transform.params) == 6:
        return (denormalized_affine(transform.params, rendered.size), transform.kind or "stored")
    return np.eye(3)[:2], "identity"


def current_warp(
    store: RecordStore,
    state: Stack,
    section: SectionRecord,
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
    position = record.position_mm
    section = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    um_per_px, source = calibrate(state, ws, record, section)
    params, kind = stored_placement(record, section)
    applied = look.warp == "applied"
    warp = current_warp(store, state, record) if store is not None and applied else None
    layers = canvas_layers(
        ws,
        state,
        record,
        section,
        um_per_px,
        position,
        params,
        look,
        zoom_px=zoom_px,
        label=f"{record.id}{orientation_words(record)} vs atlas {position:.2f} mm",
        matrix_label=transform_words(record, kind, warp=warp is not None),
        warp_record=warp,
    )
    drawn = "drawn" if warp is not None else "none"
    if warp is None and record.deformation and applied:
        drawn = "not_drawable"
    words = transform_words(record, kind, index=True)
    return layers, OverlayFacts(source == "uncalibrated", words, drawn)
