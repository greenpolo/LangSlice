"""Section pixels to atlas micrometres: the linear frame, the residual and the maps."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes, SlicePlane
from langslice.core.geometry.affine import (
    decompose_affine,
    orientation_matrix,
    pixel_center_map,
    turned,
)
from langslice.core.geometry.image import Image, homogeneous, inside
from langslice.core.geometry.linear_placement import Anchoring, anchoring_of, grid_to_plane
from langslice.core.geometry.placement import Placement, millimetres
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    DisplacementField,
    Transform,
)
from langslice.core.pictures.canvas import canvas_geometry
from langslice.core.sections.reading import prepared_size
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice
from langslice.core.space import AtlasFacts, atlas_facts
from langslice.core.stack.affine import PhysicalAffine, StoredAffine
from langslice.core.stack.record_store import FIT_LONG_EDGE

if TYPE_CHECKING:
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

SWAP = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


GridSpace = Literal["stored", "oriented"]
"""A section's pixels as its file stores them, or turned and flipped as the renders are."""

Calibration = Literal["file", "host", "uncalibrated"]
"""Where a section's pixel size comes from: its file's tags, the host's settings, or neither
(the section's width mapped onto the atlas plane's)."""


def section_grid(
    size: tuple[int, int],
    fixed_size: tuple[int, int],
    rotation_deg: int,
    flip: bool,
    *,
    space: GridSpace,
    spacing_mm: float,
) -> Image:
    """A grid of a section's pixels of *size*, as stored or oriented (*space*), placed in the
    section's millimetres: the fixed image grid of *fixed_size* has pixel ``i`` at ``i *
    spacing_mm``."""
    width, height = int(size[0]), int(size[1])
    if space == "oriented":
        to_fit = pixel_center_map((width, height), fixed_size)
    else:
        on_turned = turned((width, height), rotation_deg)
        to_fit = pixel_center_map(on_turned, fixed_size) @ orientation_matrix(
            (width, height), rotation_deg, flip
        )
    return Image.grid((height, width), np.diag([spacing_mm, spacing_mm, 1.0]) @ to_fit)


def plane_image(to_um_xy: np.ndarray, labels: np.ndarray) -> Image:
    """A native atlas plane's ids *labels* as an image in atlas micrometres (*to_um_xy*: a
    native pixel ``[x, y, 1]`` to its atlas point)."""
    held = np.asarray(to_um_xy, dtype=np.float64).reshape(3, 3)
    return Image(labels, homogeneous(held[:, :2], held[:, 2]))


def warp_transform(
    warp: DeformableRecord, fixed_size: tuple[int, int], *, with_inverse: bool = True
) -> Transform:
    """A deformation record as the transform from fixed image grid pixels to native atlas
    pixels (without *with_inverse*, one that has no inverse)."""
    size = (int(warp.section_size[0]), int(warp.section_size[1]))
    to_px = 1.0 / warp.mm_per_px
    grid = Image.grid((size[1], size[0]), np.eye(3))
    inverse = warp.inverse_field_mm if with_inverse else None
    field = DisplacementField(
        grid.with_array(np.multiply(warp.field_mm, to_px, dtype=np.float64)),
        None if inverse is None else grid.with_array(np.multiply(inverse, to_px, dtype=np.float64)),
    )
    return CompositeTransform(
        (
            AffineTransform(pixel_center_map(fixed_size, size)),
            field,
            AffineTransform(warp.placement.pixels_to_plane(warp.mm_per_px)),
        )
    )


@dataclass(frozen=True)
class SectionFrame:
    """One placed section's geometry, from its image file to the atlas: its grids lie in the
    section's millimetres (the fixed image grid of ``fixed_size`` at ``spacing_mm``),
    ``placement`` maps those millimetres to the native plane, ``plane`` holds the plane's ids
    in atlas micrometres and ``atlas`` the atlas's facts."""

    section_id: str
    file_size: tuple[int, int]
    working_size: tuple[int, int]
    fixed_size: tuple[int, int]
    spacing_mm: float
    file_um_per_px: float
    calibration_source: Calibration
    placement: Placement
    rotation_deg: int
    flip: bool
    plane: Image
    atlas: AtlasFacts

    def grid(self, size: tuple[int, int] | None = None, *, oriented: bool = False) -> Image:
        """The section's pixels at *size* (the file's own by default), as stored or *oriented*
        (:func:`section_grid`)."""
        held = self.file_size if size is None else size
        return section_grid(
            held,
            self.fixed_size,
            self.rotation_deg,
            self.flip,
            space="oriented" if oriented else "stored",
            spacing_mm=self.spacing_mm,
        )

    def to_native(
        self, warp: DeformableRecord | None = None, *, with_inverse: bool = True
    ) -> Transform:
        """The section's millimetres to native plane pixels: the linear placement, or through
        *warp*, the applied deformation."""
        if warp is None:
            return self.placement.section_to_plane
        to_fit = AffineTransform(np.linalg.inv(millimetres(self.spacing_mm)))
        return warp_transform(warp, self.fixed_size, with_inverse=with_inverse) @ to_fit

    def file_to_native(self) -> np.ndarray:
        """3x3: file pixel centres to native plane pixel centres, the linear placement."""
        return self.placement.section_to_plane.matrix @ self.grid().affine

    @property
    def native_to_um(self) -> np.ndarray:
        """3x3: a native plane pixel ``[row, col, 1]`` to atlas micrometres."""
        return self.plane.affine[:-1] @ SWAP

    def place(self, native: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Native plane points ``(..., 2)`` as atlas micrometres ``(..., 3)`` (NaN outside the
        atlas volume) and atlas ids ``(...)`` (the nearest pixel's, 0 outside)."""
        um = self.plane.index_to_physical(native)
        index = um / np.asarray(self.atlas.resolution_um, dtype=np.float64)
        within = inside(index[..., ::-1], tuple(int(n) for n in self.atlas.shape)[::-1])
        um[~within] = np.nan
        ids = np.asarray(self.plane.values(native, order=0, fill=0), dtype=np.uint32)
        ids[~within] = 0
        return um, ids

    def pixel_to_atlas_um(self, size: tuple[int, int] | None = None) -> np.ndarray:
        """3x3: a pixel ``[row, col, 1]`` of the file (or its resize to *size*) to atlas
        micrometres, the linear placement."""
        to_native = self.placement.section_to_plane.matrix @ self.grid(size).affine
        return self.native_to_um @ SWAP @ to_native @ SWAP

    def grid_um_per_px(self, size: tuple[int, int] | None = None) -> float:
        """Micrometres per pixel (along x) of the file resized to *size*."""
        if size is None:
            return self.file_um_per_px
        return self.file_um_per_px * self.file_size[0] / float(size[0])


def _file_stamp(path: str) -> tuple[int, int] | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_size, info.st_mtime_ns)


def placement_problem(state: Stack, section: SectionRecord) -> str | None:
    """Why *section* has no linear map yet (None: it has one; no transform is the identity)."""
    if not np.isfinite(section.position_mm):
        return "no finite position"
    transform = section.transform
    if transform is None:
        return None
    if transform.fraction_to_plane_mm is None:
        return "its transform is six numbers no job has read yet"
    values = np.asarray(transform.fraction_to_plane_mm, dtype=np.float64)
    return None if np.isfinite(values).all() else "the stored anchoring is not finite"


FRAME_CACHE_SECTIONS = 512


def _frame_key(state: Stack, workspace: Workspace, record: SectionRecord) -> tuple[Any, ...]:
    """Everything a section's frame depends on within one workspace."""
    path = workspace.image_path(record.id)
    settings = workspace.settings
    return (
        record.id,
        _file_stamp(path),
        bool(record.flip),
        int(record.rotation_deg),
        record.position_mm,
        state.atlas,
        state.plane,
        record.pitch_deg,
        record.yaw_deg,
        None if record.transform is None else record.transform.fraction_to_plane_mm,
        settings.stack_pixel_size_um,
        tuple(sorted(settings.file_pixel_sizes_um.items())),
    )


_FRAME_LOCK = threading.Lock()


def section_frame(state: Stack, workspace: Workspace, record: SectionRecord) -> SectionFrame:
    """The section's linear frame (``ValueError`` when it has none), memoized on the workspace
    by everything it depends on."""
    problem = placement_problem(state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    settings = workspace.settings
    if state.atlas != settings.atlas or state.plane != settings.plane:
        raise ValueError("State and workspace disagree about the atlas or plane")
    key = _frame_key(state, workspace, record)
    cache = workspace.frame_cache
    with _FRAME_LOCK:
        held = cache.get(key)
        if held is not None:
            cache.move_to_end(key)
            return cast(SectionFrame, held)
    frame = _section_frame(state, workspace, record)
    with _FRAME_LOCK:
        cache[key] = frame
        cache.move_to_end(key)
        while len(cache) > FRAME_CACHE_SECTIONS:
            cache.popitem(last=False)
    return frame


@dataclass(frozen=True)
class RenderSizes:
    """A section file's size and its working copy's (*working_factor* file pixels per working
    pixel)."""

    file_size: tuple[int, int]
    working_size: tuple[int, int]
    working_factor: float


def render_sizes(workspace: Workspace, section_id: str) -> RenderSizes:
    """The section file's sizes (:class:`RenderSizes`)."""
    working, factor = workspace.working_size(section_id)
    return RenderSizes(workspace.file_size(section_id), working, float(factor))


def physical_of(
    anchoring: Anchoring, size: tuple[int, int], spacing_mm: float, planes: AtlasPlanes
) -> PhysicalAffine:
    """An anchoring as the affine parameters status and captions show: the rotation, scales and
    shear of the section's millimetres (a grid of *size* at *spacing_mm*) on the plane's, and
    the shift of the section's middle pixel from the middle of the plane's anatomy, mm."""
    held = np.asarray(anchoring, dtype=np.float64)
    linear = held[:, :2] / (np.asarray(size, dtype=np.float64) * spacing_mm)
    ys, xs = np.nonzero(planes.sample(ANNOTATION))
    rows, cols = planes.grid_shape
    anatomy = (xs.min() + xs.max() + 1, ys.min() + ys.max() + 1) if xs.size else (cols, rows)
    middle = (np.asarray(size, dtype=np.float64) + 1) / (2 * np.asarray(size, dtype=np.float64))
    shift = held @ (*middle, 1.0) - np.multiply(anatomy, planes.px_um) / 2000.0
    parts = decompose_affine(np.column_stack([linear, shift]))
    return PhysicalAffine(
        rotation_deg=parts.rotation_deg,
        scale_x=parts.scale_x,
        scale_y=parts.scale_y,
        shear=parts.shear,
        translate_x_mm=round(float(shift[0]), 4),
        translate_y_mm=round(float(shift[1]), 4),
    )


def stored_affine(
    fixed_to_native: np.ndarray, frame: SectionFrame, planes: AtlasPlanes, *, kind: str, note: str
) -> StoredAffine:
    """The 3x3 *fixed_to_native* (fixed image grid pixels of *frame* to *planes*' native pixels)
    as the transform the stack stores: its anchoring and its affine parameters."""
    anchoring = anchoring_of(fixed_to_native, frame.fixed_size, planes)
    return StoredAffine(
        kind=kind,
        fraction_to_plane_mm=anchoring,
        physical=physical_of(anchoring, frame.fixed_size, frame.spacing_mm, planes),
        note=note.strip(),
    )


def _section_frame(state: Stack, workspace: Workspace, record: SectionRecord) -> SectionFrame:
    file_size = workspace.file_size(record.id)
    working, factor = workspace.working_size(record.id)
    unturned_render = prepared_size(working, max_long_edge=PREVIEW_LONG_EDGE)
    render_scale = factor * working[0] / float(unturned_render[0])
    file_um, given = workspace.calibration(record.id)
    source: Calibration
    if file_um is not None:
        render_um = float(file_um) * render_scale
        source = "host" if given == "host" else "file"
    else:
        from langslice.core.geometry.calibration import calibrate

        working_frame = render_slice(workspace, record, long_edge=PREVIEW_LONG_EDGE)
        render_um, _uncalibrated = calibrate(state, workspace, record, working_frame)
        file_um = render_um / render_scale
        source = "uncalibrated"
    if not np.isfinite(render_um) or render_um <= 0:
        raise ValueError(f"{record.id}: the pixel size must be finite and positive")
    rotation = int(record.rotation_deg)
    render_size = turned(unturned_render, rotation)
    unturned_fit = prepared_size(working, max_long_edge=FIT_LONG_EDGE)
    fixed_size = turned(unturned_fit, rotation)
    plane = state.plane
    position = record.position_mm
    atlas = workspace.atlas
    spacing_mm = float(render_um) * unturned_render[0] / unturned_fit[0] / 1000.0
    on_plane = AtlasPlanes.at(atlas, plane, position, record.pitch_deg, record.yaw_deg)
    held = None if record.transform is None else record.transform.fraction_to_plane_mm
    if held is None:
        geometry = canvas_geometry(render_size, render_um, on_plane)
        plane_to_fixed = (
            pixel_center_map(render_size, fixed_size) @ geometry.plane_to_section_frame()
        )
    else:
        try:
            plane_to_fixed = np.linalg.inv(grid_to_plane(held, fixed_size, on_plane))
        except np.linalg.LinAlgError as exc:
            raise ValueError("The written anchoring is singular") from exc
    return SectionFrame(
        section_id=record.id,
        file_size=file_size,
        working_size=working,
        fixed_size=fixed_size,
        spacing_mm=spacing_mm,
        file_um_per_px=float(file_um),
        calibration_source=source,
        placement=Placement.from_plane_to_pixels(
            plane,
            SlicePlane(position, record.pitch_deg, record.yaw_deg),
            plane_to_fixed,
            spacing_mm,
        ),
        rotation_deg=rotation,
        flip=bool(record.flip),
        plane=plane_image(on_plane.pixel_to_um(), np.asarray(on_plane.sample(ANNOTATION))),
        atlas=atlas_facts(atlas),
    )
