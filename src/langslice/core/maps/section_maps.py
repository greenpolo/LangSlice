"""Section pixels to atlas micrometres: the linear frame, the residual and the maps."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.affine import (
    IDENTITY_PARAMS,
    orientation_matrix,
    pixel_center_map,
    turned,
)
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.linear_placement import linear_placement_matrix
from langslice.core.geometry.placement import Placement, millimetres
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    DisplacementField,
    Transform,
)
from langslice.core.sections.reading import prepared_size, working_size
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice
from langslice.core.stack.record_store import FIT_LONG_EDGE
from langslice.runtime import executor, slots
from langslice.runtime.machine import cpu_cores

if TYPE_CHECKING:
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

SWAP = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
MARKER_DIVISIONS = 36
MARKER_MIN_SPACING_PX = 32
MARKER_JITTER = 0.2
MARKER_SEED = 0
MARKER_MARGIN_PX = 1.0


def rowcol(matrix: np.ndarray) -> np.ndarray:
    """A 3x3 on ``[x, y, 1]`` as the same map on ``[row, col, 1]``."""
    return SWAP @ np.asarray(matrix, dtype=np.float64) @ SWAP


def section_grid(
    size: tuple[int, int],
    fixed_size: tuple[int, int],
    rotation_deg: int,
    flip: bool,
    *,
    oriented: bool,
    spacing_mm: float,
) -> Image:
    """A grid of a section's pixels, *size* ``(width, height)``, placed in the
    section's millimetres: the fixed image grid of *fixed_size*'s pixel ``i`` at ``i *
    spacing_mm``. The section as stored (*oriented* False) or turned and flipped
    as the renders are (True), resized either way to the whole section.
    """
    width, height = int(size[0]), int(size[1])
    if oriented:
        to_fit = pixel_center_map((width, height), fixed_size)
    else:
        on_turned = turned((width, height), rotation_deg)
        to_fit = pixel_center_map(on_turned, fixed_size) @ orientation_matrix(
            (width, height), rotation_deg, flip
        )
    return Image.grid((height, width), np.diag([spacing_mm, spacing_mm, 1.0]) @ to_fit)


def plane_image(to_um_xy: np.ndarray, labels: np.ndarray) -> Image:
    """A native atlas plane as an image in atlas micrometres: *labels* (its ids,
    ``(rows, cols)``) and *to_um_xy* (3x3, a native pixel ``[x, y, 1]`` to its
    atlas point).
    """
    held = np.asarray(to_um_xy, dtype=np.float64).reshape(3, 3)
    return Image(labels, homogeneous(held[:, :2], held[:, 2]))


def volume_grid(shape: Any, resolution_um: Any) -> Image:
    """The atlas volume's grid (no pixels): voxel ``i`` of array axis ``k`` at ``i
    * resolution_um[k]`` micrometres.
    """
    dims = len(shape)
    linear = np.zeros((dims, dims))
    for axis, spacing in enumerate(resolution_um):
        linear[axis, dims - 1 - axis] = float(spacing)
    return Image.grid(tuple(int(n) for n in shape), homogeneous(linear, np.zeros(dims)))


def warp_transform(
    warp: DeformableRecord, fixed_size: tuple[int, int], *, with_inverse: bool = True
) -> Transform:
    """A deformation record as the transform from fixed image grid pixels to native atlas pixels.

    Without *with_inverse* the transform has no inverse, which spares converting the record's
    inverse field for a caller that only moves points forward.
    """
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
    """One placed section's geometry, from its image file to the atlas.

    Its grids (:meth:`grid`: the file, its working copy, any resize) lie in the
    section's millimetres, the fixed image grid's pixel ``i`` (``fixed_size``, the
    oriented grid the fits and the written transforms work on) at ``i *
    spacing_mm``; ``placement`` is the section's linear placement on those
    millimetres (normalized on the oriented ``render_size`` render at
    ``render_um_per_px``); ``plane`` is the native plane, its ids in atlas
    micrometres (:func:`plane_image`), and ``volume`` the atlas volume's grid.
    """

    section_id: str
    file_size: tuple[int, int]
    working_size: tuple[int, int]
    working_factor: float
    fixed_size: tuple[int, int]
    spacing_mm: float
    render_size: tuple[int, int]
    render_um_per_px: float
    file_um_per_px: float
    calibration_source: str
    placement: Placement
    rotation_deg: int
    flip: bool
    plane: Image
    volume: Image
    atlas: dict[str, Any]

    def grid(self, size: tuple[int, int] | None = None, *, oriented: bool = False) -> Image:
        """The section's pixels at *size* (the file's own by default), as stored
        or *oriented*, on the fixed image grid (:func:`section_grid`).
        """
        held = self.file_size if size is None else size
        return section_grid(
            held,
            self.fixed_size,
            self.rotation_deg,
            self.flip,
            oriented=oriented,
            spacing_mm=self.spacing_mm,
        )

    def to_native(
        self, warp: DeformableRecord | None = None, *, with_inverse: bool = True
    ) -> Transform:
        """The section's millimetres to native atlas-plane pixels: the linear
        placement, or through *warp*, the applied deformation (:func:`warp_transform`)."""
        if warp is None:
            return self.placement.section_to_plane
        to_fit = AffineTransform(np.linalg.inv(millimetres(self.spacing_mm)))
        return warp_transform(warp, self.fixed_size, with_inverse=with_inverse) @ to_fit

    def file_to_native(self) -> np.ndarray:
        """3x3 on ``[x, y, 1]``: file pixel centres to native plane pixel centres,
        the linear placement.
        """
        return self.placement.section_to_plane.matrix @ self.grid().affine

    @property
    def native_to_um(self) -> np.ndarray:
        """3x3: a native plane pixel ``[row, col, 1]`` to atlas micrometres."""
        return self.plane.affine[:-1] @ SWAP

    def place(self, native: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Native atlas-plane points ``(..., 2)`` as atlas micrometres ``(...,
        3)`` (NaN outside the atlas volume) and atlas ids ``(...)`` (the
        plane's nearest pixel, 0 outside).
        """
        um = self.plane.index_to_physical(native)
        inside = self.volume.contains(um)
        um[~inside] = np.nan
        ids = np.asarray(self.plane.values(native, order=0, fill=0), dtype=np.uint32)
        ids[~inside] = 0
        return um, ids

    def pixel_to_atlas_um(self, size: tuple[int, int] | None = None) -> np.ndarray:
        """3x3: a pixel ``[row, col, 1]`` of the file (or of its resize to *size*)
        to atlas micrometres, the linear placement.
        """
        to_native = self.placement.section_to_plane.matrix @ self.grid(size).affine
        return self.native_to_um @ rowcol(to_native)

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


def stored_params(section: SectionRecord) -> tuple[float, ...]:
    """The section's six stored numbers (the identity without a transform)."""
    transform = section.transform
    params = IDENTITY_PARAMS if transform is None else transform.params
    return tuple(float(v) for v in params)


def placement_problem(state: Stack, section: SectionRecord) -> str | None:
    """Why *section* has no linear map yet (None: it has one). A section without a
    transform is placed by the identity.
    """
    if not np.isfinite(section.position_mm):
        return "no finite position"
    transform = section.transform
    if transform is None:
        return None
    if transform.stale:
        return "the stored transform is marked stale"
    params = transform.params
    try:
        values = np.asarray(params, dtype=np.float64)
    except (TypeError, ValueError):
        return "the stored transform has no six numbers"
    if values.shape != (6,) or not np.isfinite(values).all():
        return "the stored transform has no six numbers"
    return None


def placed_sections(state: Stack) -> list[SectionRecord]:
    """The sections that have a linear map (:func:`placement_problem`), in the
    stack's order.
    """
    return [section for section in state.in_order() if placement_problem(state, section) is None]


SCALE_UNKNOWN = (
    "pixel size unknown: neither the file nor the host gives one, so the "
    "section image's width is mapped onto the atlas plane's width at this "
    "position (uncalibrated), as the pictures draw it"
)


def scale_problem(frame: SectionFrame) -> str | None:
    """Why *frame*'s scale is not a calibration (None: it is one)."""
    return SCALE_UNKNOWN if frame.calibration_source == "uncalibrated" else None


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
        stored_params(record),
        json.dumps(settings.supplied_pixel_size, default=str),
    )


_FRAME_LOCK = threading.Lock()


def section_frame(state: Stack, workspace: Workspace, record: SectionRecord) -> SectionFrame:
    """The section's linear frame (``ValueError`` when it has none:
    :func:`placement_problem`). Memoized on the workspace by the key of
    everything it depends on, so a section's frames at candidate planes or
    transforms are kept beside its own.
    """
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
    """The sizes one section file is mapped through (:func:`render_sizes`): the
    file, its working copy (``working_factor`` file pixels per working pixel),
    the unturned :data:`PREVIEW_LONG_EDGE` render the six stored numbers are
    normalized against, and ``render_scale``, file pixels per render pixel
    along x.
    """

    file_size: tuple[int, int]
    working_size: tuple[int, int]
    working_factor: float
    unturned_render: tuple[int, int]
    render_scale: float


def render_sizes(workspace: Workspace, section_id: str) -> RenderSizes:
    """The section file's sizes (see :class:`RenderSizes`), from the file header
    when it can, else from its working copy.
    """
    from PIL import Image

    path = workspace.image_path(section_id)
    with Image.open(path) as handle:
        file_size = (int(handle.size[0]), int(handle.size[1]))
    cached = workspace.source_cache.get(section_id)
    if cached is not None:
        working, factor = (int(cached[0].size[0]), int(cached[0].size[1])), float(cached[1])
    else:
        found = working_size(path)
        if found is None:
            source, factor = workspace.working_source(section_id)
            working = (int(source.size[0]), int(source.size[1]))
        else:
            working, factor = found
    unturned_render = prepared_size(working, max_long_edge=PREVIEW_LONG_EDGE)
    return RenderSizes(
        file_size=file_size,
        working_size=working,
        working_factor=float(factor),
        unturned_render=unturned_render,
        render_scale=factor * working[0] / float(unturned_render[0]),
    )


def _section_frame(state: Stack, workspace: Workspace, record: SectionRecord) -> SectionFrame:
    from langslice.core.pictures.layers import atlas_facts

    sizes = render_sizes(workspace, record.id)
    file_size, working, factor = sizes.file_size, sizes.working_size, sizes.working_factor
    unturned_render, render_scale = sizes.unturned_render, sizes.render_scale
    file_um, source = workspace.calibration(record.id)
    if file_um is not None:
        render_um = float(file_um) * render_scale
    else:
        from langslice.core.geometry.calibration import calibrate

        working_frame = render_slice(workspace, record, long_edge=PREVIEW_LONG_EDGE)
        render_um, source = calibrate(state, workspace, record, working_frame)
        file_um = render_um / render_scale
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
    plane_to_render, geometry = linear_placement_matrix(
        render_size,
        render_um,
        atlas,
        position,
        plane,
        record.pitch_deg,
        record.yaw_deg,
        stored_params(record),
    )
    facts = atlas_facts(atlas)
    on_plane = AtlasPlanes.at(atlas, plane, position, record.pitch_deg, record.yaw_deg)
    return SectionFrame(
        section_id=record.id,
        file_size=file_size,
        working_size=working,
        working_factor=float(factor),
        fixed_size=fixed_size,
        spacing_mm=spacing_mm,
        render_size=render_size,
        render_um_per_px=float(render_um),
        file_um_per_px=float(file_um),
        calibration_source=str(source or ""),
        placement=Placement.from_plane_to_pixels(
            plane,
            SlicePlane(position, record.pitch_deg, record.yaw_deg),
            pixel_center_map(render_size, fixed_size) @ plane_to_render,
            spacing_mm,
        ),
        rotation_deg=rotation,
        flip=bool(record.flip),
        plane=plane_image(on_plane.pixel_to_um("xy"), np.asarray(geometry.annotation)),
        volume=volume_grid(facts["shape"], facts["resolution_um"]),
        atlas=facts,
    )


POINT_ROW = 1024


def point_rows(values: np.ndarray) -> np.ndarray:
    """A 1-D array of point coordinates laid out as rows of :data:`POINT_ROW` (the
    last padded with its last value), for a 2-D sampler; ``[:n]`` of the
    result's ravel gives the points back.
    """
    flat = np.ravel(np.asarray(values, dtype=np.float64))
    pad = (-len(flat)) % POINT_ROW if len(flat) > POINT_ROW else 0
    if pad:
        flat = np.concatenate([flat, np.full(pad, flat[-1])])
    return flat.reshape(-1, min(len(flat), POINT_ROW) or 1)


@dataclass(frozen=True)
class SectionMaps:
    """One section's maps on one grid (the file resized to ``grid_size``).

    ``coords`` (rows, cols, 3) float32 atlas micrometres, NaN outside the atlas
    volume; ``labels`` (rows, cols) uint32 atlas ids, 0 there; ``residual``
    (rows, cols, 2) float32 ``(drow, dcol)`` in grid pixels, None without a
    deformation, such that ``coords[r, c] = pixel_to_atlas_um @ [r + drow, c +
    dcol, 1]``.
    """

    section_id: str
    grid_size: tuple[int, int]
    full_resolution: bool
    um_per_px: float
    pixel_to_atlas_um: np.ndarray
    coords: np.ndarray
    labels: np.ndarray
    residual: np.ndarray | None


@dataclass(frozen=True)
class MapTiles:
    """How a section's maps are cut into tiles, each computed on one thread.

    *pixels* is the most a tile holds: small enough that the arrays of its arithmetic are not
    each a fresh run of the system's pages (several times slower than a cached one), large
    enough that a thread works for a while between the points where it gives the interpreter's
    lock up and waits to get it back (on tiles of 16K pixels more threads are no faster than
    one). *columns* is the widest a tile is: the matrix products of a row of a tile are
    ``columns`` by 3 by 3, below the size at which the linear algebra library hands a product
    to threads of its own, so many callers can compute maps at once, which that library does
    not survive for large products. *workers* is the most tiles in flight: beyond it threads
    only wait for the lock.
    """

    pixels: int = 1 << 16
    columns: int = 1 << 13
    workers: int = 8


MAP_TILES = MapTiles()


def tile_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The ``(row start, row stop, column start, column stop)`` of each tile of a *width* by
    *height* grid, whole rows where a row fits in a tile. Together they cover every pixel once,
    so the arrays they fill start unwritten."""
    columns = max(1, min(width, MAP_TILES.columns, MAP_TILES.pixels))
    rows = max(1, MAP_TILES.pixels // columns)
    return [
        (r0, min(height, r0 + rows), c0, min(width, c0 + columns))
        for r0 in range(0, height, rows)
        for c0 in range(0, width, columns)
    ]


def run_tiles(fill: Callable[[tuple[int, int, int, int]], None], boxes: Sequence[Any]) -> None:
    """Call *fill* on each of *boxes*, on up to ``MAP_TILES.workers`` of the machine's free
    cores at once. A tile writes its own pixels, so their order does not matter. A caller that
    already holds a core's turn (:mod:`langslice.runtime.slots`) shares the cores out itself,
    and its tiles run one by one.
    """
    if "cpu" in slots.held() or len(boxes) <= 1:
        for box in boxes:
            fill(box)
        return
    each = executor.Cost(cpu=-(-cpu_cores() // MAP_TILES.workers))
    with executor.turns(executor.Cost(cpu=executor.workers_for(len(boxes), each))):
        executor.map(fill, boxes, cost=each)


@dataclass(frozen=True)
class _FieldAxis:
    """Where the points of one grid axis fall along one axis of a displacement field, as
    :meth:`~langslice.core.geometry.image.Image.values` reads it linearly: ``position`` each
    point's field coordinate, ``low`` the field pixel at or below it (clamped to the field),
    ``step`` and ``rest`` the weights of the pixel above and of ``low``, ``bump`` the step to the
    pixel above (0 on an axis one pixel long)."""

    position: np.ndarray
    low: np.ndarray
    step: np.ndarray
    rest: np.ndarray
    bump: int

    @classmethod
    def of(cls, position: np.ndarray, extent: int) -> _FieldAxis:
        """The axis of *position* on a field axis *extent* pixels long."""
        clamped = np.clip(position, 0.0, extent - 1.0)
        low = np.clip(np.floor(clamped), 0, max(extent - 2, 0))
        step = clamped - low
        return cls(position, low.astype(np.intp), step, 1.0 - step, 1 if extent >= 2 else 0)


@dataclass(frozen=True)
class _SeparableWarp:
    """A grid's points through a 2-D displacement field when every transform before it maps
    each grid axis onto one field axis: each grid column then reads the same field column (row
    when *swapped*, after an odd number of quarter turns) and each grid row the same field row,
    so a tile's displacements are gathered from 1-D lookups (:class:`_FieldAxis`) instead of
    from each point's own index, and added in :meth:`Image.values`'s order, so the points are
    the same numbers as moving the grid through the transforms one by one."""

    x: _FieldAxis
    y: _FieldAxis
    swapped: bool
    field_x: np.ndarray
    field_y: np.ndarray
    post: AffineTransform

    def native(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """Native atlas-plane points ``(r1 - r0, c1 - c0, 2)`` of the tile ``[r0:r1, c0:c1]``."""
        rows, cols = slice(r0, r1), slice(c0, c1)
        along_x, along_y = (rows, cols) if self.swapped else (cols, rows)
        x_low = self.x.low[along_x]
        y_low = self.y.low[along_y]
        x_rest = self.x.rest[None, along_x]
        x_step = self.x.step[None, along_x]
        y_rest = self.y.rest[along_y, None]
        y_step = self.y.step[along_y, None]
        weights = (x_rest * y_rest, x_rest * y_step, x_step * y_rest, x_step * y_step)
        start = int(x_low.min())
        stop = int(x_low.max()) + self.x.bump + 1
        x_at = x_low - start
        x_up = x_at + self.x.bump
        y_up = y_low + self.y.bump
        moved: list[np.ndarray] = []
        for plane in (self.field_x, self.field_y):
            lower = plane[y_low, start:stop]
            upper = plane[y_up, start:stop]
            total = lower[:, x_at] * weights[0]
            total += 0.0
            total += upper[:, x_at] * weights[1]
            total += lower[:, x_up] * weights[2]
            total += upper[:, x_up] * weights[3]
            moved.append(total)
        warped_x = self.x.position[None, along_x] + moved[0]
        warped_y = self.y.position[along_y, None] + moved[1]
        warped = np.empty((r1 - r0, c1 - c0, 2), dtype=np.float64)
        warped[..., 0] = warped_x.T if self.swapped else warped_x
        warped[..., 1] = warped_y.T if self.swapped else warped_y
        return self.post.transform_points(warped)


def _quarter_turned(matrix: np.ndarray) -> bool | None:
    """Whether the affine *matrix* (3x3) swaps the two axes (True) or keeps each on itself
    (False); None when it mixes them."""
    if matrix[0, 1] == 0.0 and matrix[1, 0] == 0.0:
        return False
    if matrix[0, 0] == 0.0 and matrix[1, 1] == 0.0:
        return True
    return None


def _separable_warp(to_native: Transform, width: int, height: int) -> _SeparableWarp | None:
    """*to_native* as a :class:`_SeparableWarp` over a *width* by *height* grid: affines that
    each keep or swap the axes, an identity-gridded 2-D displacement field and one affine; None
    for any other transform."""
    if not isinstance(to_native, CompositeTransform) or len(to_native.transforms) < 2:
        return None
    *before, field_step, post = to_native.transforms
    if not isinstance(field_step, DisplacementField) or not isinstance(post, AffineTransform):
        return None
    field = field_step.field
    if field.dimension != 2 or not np.array_equal(field.affine, np.eye(3)):
        return None
    swapped = False
    along_cols = np.column_stack([np.arange(width, dtype=np.float64), np.zeros(width)])
    along_rows = np.column_stack([np.zeros(height), np.arange(height, dtype=np.float64)])
    for step in before:
        if not isinstance(step, AffineTransform) or step.matrix.shape != (3, 3):
            return None
        turned = _quarter_turned(step.matrix)
        if turned is None:
            return None
        swapped ^= turned
        along_cols = step.transform_points(along_cols)
        along_rows = step.transform_points(along_rows)
    values = np.asarray(field.array, dtype=np.float64)
    field_rows, field_cols = values.shape[:2]
    x_position, y_position = (
        (along_rows[:, 0], along_cols[:, 1]) if swapped else (along_cols[:, 0], along_rows[:, 1])
    )
    return _SeparableWarp(
        x=_FieldAxis.of(x_position, field_cols),
        y=_FieldAxis.of(y_position, field_rows),
        swapped=swapped,
        field_x=np.ascontiguousarray(values[..., 0]),
        field_y=np.ascontiguousarray(values[..., 1]),
        post=post,
    )


class GridSampler:
    """A section's grid of *size* ``(width, height)`` moved to native atlas-plane pixels tile by
    tile, through *warp* when given: through a :class:`_SeparableWarp` when the transform has
    that shape, else point by point."""

    def __init__(self, frame: SectionFrame, warp: DeformableRecord | None, size: tuple[int, int]):
        width, height = int(size[0]), int(size[1])
        self.grid = frame.grid((width, height))
        self.to_native = frame.to_native(warp, with_inverse=False) @ AffineTransform(
            self.grid.affine
        )
        self.cols = np.arange(width, dtype=np.float64)
        self.rows = np.arange(height, dtype=np.float64)
        self._separable = _separable_warp(self.to_native, width, height)

    @property
    def separable(self) -> bool:
        """Whether the grid moves through a :class:`_SeparableWarp`."""
        return self._separable is not None

    def native(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """Native atlas-plane points ``(r1 - r0, c1 - c0, 2)`` of the tile ``[r0:r1, c0:c1]``."""
        if self._separable is not None:
            return self._separable.native(r0, r1, c0, c1)
        return self.to_native.transform_points(self.grid.index_grid(r0, r1)[:, c0:c1])


@dataclass(frozen=True)
class SectionLabels:
    """One section's labels on one grid (the file resized to ``grid_size``), without its
    coordinates: ``labels`` (rows, cols) uint32 atlas ids, 0 outside the atlas volume, and
    ``left`` (rows, cols) bool, the pixels in the animal's left hemisphere, as
    :class:`SectionMaps` places them."""

    section_id: str
    grid_size: tuple[int, int]
    um_per_px: float
    labels: np.ndarray
    left: np.ndarray


def section_labels(
    workspace: Workspace,
    frame: SectionFrame,
    warp: DeformableRecord | None,
    *,
    size: tuple[int, int] | None = None,
) -> SectionLabels:
    """The section's :class:`SectionLabels` on its working copy's grid, or with *size*
    ``(width, height)`` on the file resized to it: the labels and hemispheres of
    :func:`section_maps`, without holding its coordinates. Each tile's hemispheres are found as
    it is placed when the atlas splits them at the midline (:attr:`AtlasPlanes.splits_at_midline`);
    otherwise the coordinates are kept and every pixel is split at once, as the split depends on
    all of them."""
    width, height = (int(n) for n in (size or frame.working_size))
    sampler = GridSampler(frame, warp, (width, height))
    resolution = np.asarray(frame.atlas["resolution_um"], dtype=np.float64)
    hemispheres = AtlasPlanes.at(workspace.atlas, "coronal", 0.0)
    by_tile = hemispheres.splits_at_midline
    coords = None if by_tile else np.empty((height, width, 3), dtype=np.float32)
    labels = np.empty((height, width), dtype=np.uint32)
    left = np.zeros((height, width), dtype=bool)

    def fill(box: tuple[int, int, int, int]) -> None:
        r0, r1, c0, c1 = box
        um, ids = frame.place(sampler.native(r0, r1, c0, c1))
        labels[r0:r1, c0:c1] = ids
        if coords is not None:
            coords[r0:r1, c0:c1] = um
            return
        inside = ids > 0
        if inside.any():
            points = um[inside].astype(np.float32)
            voxels = np.divide(points, resolution, dtype=np.float64).T
            left[r0:r1, c0:c1][inside] = hemispheres.left_of_voxels(voxels)

    run_tiles(fill, tile_boxes(width, height))
    inside = labels > 0
    if coords is not None and inside.any():
        points = np.compress(inside.ravel(), coords.reshape(-1, 3), axis=0)
        voxels = np.divide(points, resolution, dtype=np.float64).T
        left[inside] = hemispheres.left_of_voxels(voxels)
    return SectionLabels(
        section_id=frame.section_id,
        grid_size=(width, height),
        um_per_px=frame.grid_um_per_px((width, height)),
        labels=labels,
        left=left,
    )


def section_maps(
    workspace: Workspace,
    frame: SectionFrame,
    warp: DeformableRecord | None,
    *,
    full_resolution: bool = False,
    size: tuple[int, int] | None = None,
    with_residual: bool = True,
) -> SectionMaps:
    """The section's coordinate, label and residual maps (:class:`SectionMaps`) on
    its working copy's grid, with *full_resolution* on the file's own pixels, or
    with *size* ``(width, height)`` on the file resized to it. Without *with_residual* the
    residual is left out (None, as without a deformation), which a caller that reads only the
    coordinates and labels does not pay for.
    """
    if size is None:
        size = frame.file_size if full_resolution else frame.working_size
    else:
        full_resolution = tuple(size) == frame.file_size
    width, height = int(size[0]), int(size[1])
    sampler = GridSampler(frame, warp, (width, height))
    back = (
        (frame.to_native() @ AffineTransform(sampler.grid.affine)).inverse()
        if warp is not None and with_residual
        else None
    )
    coords = np.empty((height, width, 3), dtype=np.float32)
    labels = np.empty((height, width), dtype=np.uint32)
    residual = np.empty((height, width, 2), dtype=np.float32) if back is not None else None

    def fill(box: tuple[int, int, int, int]) -> None:
        r0, r1, c0, c1 = box
        native = sampler.native(r0, r1, c0, c1)
        coords[r0:r1, c0:c1], labels[r0:r1, c0:c1] = frame.place(native)
        if residual is not None and back is not None:
            moved = back.transform_points(native)
            moved[..., 0] -= sampler.cols[None, c0:c1]
            moved[..., 1] -= sampler.rows[r0:r1, None]
            residual[r0:r1, c0:c1] = moved[..., ::-1].astype(np.float32)

    run_tiles(fill, tile_boxes(width, height))
    return SectionMaps(
        section_id=frame.section_id,
        grid_size=(width, height),
        full_resolution=bool(full_resolution),
        um_per_px=frame.grid_um_per_px((width, height)),
        pixel_to_atlas_um=frame.pixel_to_atlas_um((width, height)),
        coords=coords,
        labels=labels,
        residual=residual,
    )


def marker_grid(
    size: tuple[int, int],
    *,
    divisions: int = MARKER_DIVISIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Lay out the section points of VisuAlign markers over an image of *size*
    ``(width, height)``.

    *divisions* is the steps along the long edge (fewer when a step would be
    shorter than :data:`MARKER_MIN_SPACING_PX`). Returns flat ``x``, ``y``
    arrays of continuous pixel coordinates (top-left corner at 0): a grid from
    :data:`MARKER_MARGIN_PX` outside the image on every side, each point moved
    by up to :data:`MARKER_JITTER` of a step (the same every call), the
    outline's points along it only.
    """
    width, height = (float(value) for value in size)
    margin = MARKER_MARGIN_PX
    long_edge = max(width, height) + 2.0 * margin
    step = max(MARKER_MIN_SPACING_PX, long_edge / max(1, divisions))
    columns = max(2, round((width + 2.0 * margin) / step) + 1)
    rows = max(2, round((height + 2.0 * margin) / step) + 1)
    xs = np.linspace(-margin, width + margin, columns)
    ys = np.linspace(-margin, height + margin, rows)
    grid_x, grid_y = np.meshgrid(xs, ys)

    generator = np.random.default_rng(MARKER_SEED)
    limit = MARKER_JITTER
    step_x = (width + 2.0 * margin) / (columns - 1)
    step_y = (height + 2.0 * margin) / (rows - 1)
    shift_x = generator.uniform(-limit, limit, size=(rows, columns)) * step_x
    shift_y = generator.uniform(-limit, limit, size=(rows, columns)) * step_y
    shift_x[:, [0, -1]] = 0.0
    shift_y[[0, -1], :] = 0.0
    return (grid_x + shift_x).ravel(), (grid_y + shift_y).ravel()


def residual_markers(
    frame: SectionFrame,
    warp: DeformableRecord,
) -> list[list[float]]:
    """Make VisuAlign markers of a section's deformation (*frame*: its linear
    placement, *warp*: its applied deformation record).

    Returns ``[x, y, nx, ny]`` per point of :func:`marker_grid`, in the file's
    continuous pixel coordinates (top-left corner at 0; a pixel centre at index
    + 0.5): the section point ``(nx, ny)`` corresponds to the point ``(x, y)``
    of the linearly anchored atlas plane (VisuAlign's direction).
    ``ValueError`` when a marker is not finite.
    """
    grid_x, grid_y = marker_grid(frame.file_size)
    to_file = AffineTransform(frame.grid().affine)
    native = (frame.to_native(warp, with_inverse=False) @ to_file).transform_points(
        np.column_stack([grid_x, grid_y]) - 0.5
    )
    linear = (frame.to_native() @ to_file).inverse().transform_points(native)
    markers = np.column_stack([linear + 0.5, grid_x, grid_y])
    if not np.isfinite(markers).all():
        raise ValueError(f"{frame.section_id}: the residual markers are not finite")
    return cast("list[list[float]]", markers.tolist())
