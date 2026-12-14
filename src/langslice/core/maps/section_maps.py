"""Section pixels to atlas micrometres: the linear frame, the residual and the maps.

The geometry behind the job folder's public files: ``registration.json`` and,
per section, ``coords.tif``, ``labels.tif`` and ``residual.tif`` (written by
:mod:`langslice.job.exports.public_files`). One path from the stored parameters
to the
atlas, the one every picture and fit uses: the six stored numbers are placed by
:func:`langslice.core.fits.frame.linear_placement_matrix` on the section's
:data:`~langslice.core.sections.renders.PREVIEW_LONG_EDGE` working frame (the
frame they are normalized against), the native atlas plane is mapped to
BrainGlobe micrometres by
:meth:`langslice.core.atlas.planes.AtlasPlanes.pixel_to_index` times the resolution
(as :func:`langslice.core.pictures.layers.frame_record` does for a picture),
and an applied deformation is the record's own field and placement
(:class:`langslice.core.fits.deformable.record.DeformableRecord`), composed
exactly as its pictures compose it (residual first, then the linear placement
undone).

Conventions (BrainGlobe's): atlas micrometres in the atlas's
own axis order, voxel ``i``'s centre at ``i * resolution``; image pixels are
``[row, col]`` with pixel centres at integers, row 0 the top of the image
FILE as stored (no rotation or flip applied: those are part of the mapping).

- :class:`SectionFrame` / :func:`section_frame`: one placed section's
  geometry (memoized on the workspace, so every write can rewrite
  ``registration.json`` cheaply): its grids as
  :class:`~langslice.core.geometry.image.Image` grids on the fit grid's
  pixels (:func:`section_grid`), the transform from the fit grid to the
  native atlas plane (:meth:`SectionFrame.to_native`, linear or through an
  applied deformation, either way), and the plane as an image in atlas
  micrometres (:meth:`SectionFrame.place` gives a native point's atlas point
  and id).
- :func:`section_maps`: the per-pixel maps on a grid (the working copy by
  default, or the file's own pixels): coordinates (NaN outside the atlas
  volume), atlas ids (nearest neighbour on the native plane, as the
  pictures' labels layer and the deformable record's labels), and the
  residual ``d`` such that ``coords[p] = pixel_to_atlas_um @ [p + d(p), 1]``.
- :func:`residual_markers`: VisuAlign-style ``[x, y, nx, ny]`` markers of
  the residual on :func:`marker_grid`'s points (a grid moved slightly off
  the pixel lattice), in the file's continuous pixel coordinates.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, PlaneCut
from langslice.core.fits.deformation import FIT_LONG_EDGE
from langslice.core.fits.frame import linear_placement_matrix
from langslice.core.geometry.affine import IDENTITY_PARAMS, pixel_center_map
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    DisplacementField,
    Transform,
)
from langslice.core.sections.reading import prepared_size, working_size
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_slice

if TYPE_CHECKING:
    from langslice.core.fits.deformable.record import DeformableRecord
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

SWAP = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
BLOCK_ROWS = 256
MARKER_DIVISIONS = 36
MARKER_MIN_SPACING_PX = 32
MARKER_JITTER = 0.2
MARKER_SEED = 0
MARKER_MARGIN_PX = 1.0


def rowcol(matrix: np.ndarray) -> np.ndarray:
    """A 3x3 on ``[x, y, 1]`` as the same map on ``[row, col, 1]``."""
    return SWAP @ np.asarray(matrix, dtype=np.float64) @ SWAP


def orientation_matrix(size: tuple[int, int], rotation_deg: int, flip: bool) -> np.ndarray:
    """3x3 on ``[x, y, 1]``: pixel centres of an unturned render of *size*
    (width, height) onto the render as turned and flipped
    (:func:`langslice.core.sections.renders.render_slice`: ROTATE first, then
    FLIP).
    PIL's quarter turns are counter-clockwise."""
    width, height = float(size[0]), float(size[1])
    rotation = int(rotation_deg) % 360
    if rotation == 90:
        turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, width - 1.0], [0.0, 0.0, 1.0]])
        turned_width = height
    elif rotation == 180:
        turn = np.array([[-1.0, 0.0, width - 1.0], [0.0, -1.0, height - 1.0], [0.0, 0.0, 1.0]])
        turned_width = width
    elif rotation == 270:
        turn = np.array([[0.0, -1.0, height - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        turned_width = height
    else:
        turn = np.eye(3)
        turned_width = width
    if flip:
        turn = np.array([[-1.0, 0.0, turned_width - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ turn
    return turn


def turned(size: tuple[int, int], rotation_deg: int) -> tuple[int, int]:
    """The size a quarter turn of *rotation_deg* gives *size* (either way)."""
    return (size[1], size[0]) if int(rotation_deg) % 180 == 90 else (size[0], size[1])


def section_grid(
    size: tuple[int, int],
    fit_size: tuple[int, int],
    rotation_deg: int,
    flip: bool,
    *,
    oriented: bool,
) -> Image:
    """A grid of a section's pixels, *size* ``(width, height)``, placed on
    the fit grid of *fit_size*: the section as stored (*oriented* False) or
    turned and flipped as the renders are (True), resized either way to the
    whole section."""
    width, height = int(size[0]), int(size[1])
    if oriented:
        to_fit = pixel_center_map((width, height), fit_size)
    else:
        on_turned = turned((width, height), rotation_deg)
        to_fit = pixel_center_map(on_turned, fit_size) @ orientation_matrix(
            (width, height), rotation_deg, flip
        )
    return Image.grid((height, width), to_fit)


def plane_image(to_um_xy: np.ndarray, labels: np.ndarray) -> Image:
    """A native atlas plane as an image in atlas micrometres: *labels* (its
    ids, ``(rows, cols)``) and *to_um_xy* (3x3, a native pixel ``[x, y, 1]``
    to its atlas point,
    :meth:`~langslice.core.atlas.planes.AtlasPlanes.pixel_to_um`)."""
    held = np.asarray(to_um_xy, dtype=np.float64).reshape(3, 3)
    return Image(labels, homogeneous(held[:, :2], held[:, 2]))


def volume_grid(shape: Any, resolution_um: Any) -> Image:
    """The atlas volume's grid (no pixels): voxel ``i`` of array axis ``k``
    at ``i * resolution_um[k]`` micrometres, the atlas's axis order."""
    dims = len(shape)
    linear = np.zeros((dims, dims))
    for axis, spacing in enumerate(resolution_um):
        linear[axis, dims - 1 - axis] = float(spacing)
    return Image.grid(tuple(int(n) for n in shape), homogeneous(linear, np.zeros(dims)))


def warp_transform(warp: DeformableRecord, fit_size: tuple[int, int]) -> Transform:
    """A deformation record as the transform from fit-grid pixels (of
    *fit_size*) to native atlas pixels: onto the record's own grid, displaced
    by its field (linear, the nearest edge carried on), its placement undone.
    Its inverse goes back through the record's inverse field."""
    size = (int(warp.section_size[0]), int(warp.section_size[1]))
    to_px = 1.0 / warp.mm_per_px
    grid = Image.grid((size[1], size[0]), np.eye(3))
    inverse = warp.inverse_field_mm
    field = DisplacementField(
        grid.with_array(np.asarray(warp.field_mm, dtype=np.float64) * to_px),
        None if inverse is None else grid.with_array(np.asarray(inverse, np.float64) * to_px),
    )
    return CompositeTransform(
        (
            AffineTransform(pixel_center_map(fit_size, size)),
            field,
            AffineTransform(np.linalg.inv(warp.placement.atlas_to_section)),
        )
    )


@dataclass(frozen=True)
class SectionFrame:
    """One placed section's geometry, from its image file to the atlas.

    Its grids (:meth:`grid`: the file, its working copy, any resize) lie on
    the fit grid's pixels (``fit_size``, the oriented grid the fits and the
    written transforms work on); ``atlas_to_fit`` takes native atlas-plane
    pixel centres onto it under the linear placement
    (:func:`~langslice.core.fits.frame.linear_placement_matrix`, normalized
    on the oriented ``render_size`` render at ``render_um_per_px``);
    ``plane`` is the native plane, its ids in atlas micrometres
    (:func:`plane_image`), and ``volume`` the atlas volume's grid.
    """

    section_id: str
    file_size: tuple[int, int]
    working_size: tuple[int, int]
    working_factor: float
    fit_size: tuple[int, int]
    render_size: tuple[int, int]
    render_um_per_px: float
    file_um_per_px: float
    calibration_source: str
    cut: PlaneCut
    rotation_deg: int
    flip: bool
    atlas_to_fit: np.ndarray
    plane: Image
    volume: Image
    atlas: dict[str, Any]

    def grid(self, size: tuple[int, int] | None = None, *, oriented: bool = False) -> Image:
        """The section's pixels at *size* (the file's own by default), as
        stored or *oriented*, on the fit grid (:func:`section_grid`)."""
        held = self.file_size if size is None else size
        return section_grid(held, self.fit_size, self.rotation_deg, self.flip, oriented=oriented)

    def to_native(self, warp: DeformableRecord | None = None) -> Transform:
        """Fit-grid pixels to native atlas-plane pixels: the linear
        placement, or through *warp*, the applied deformation."""
        if warp is None:
            return AffineTransform(np.linalg.inv(self.atlas_to_fit))
        return warp_transform(warp, self.fit_size)

    def file_to_native(self) -> np.ndarray:
        """3x3 on ``[x, y, 1]``: file pixel centres -> native plane pixel
        centres, the linear placement."""
        return np.linalg.inv(self.atlas_to_fit) @ self.grid().affine

    @property
    def native_to_um(self) -> np.ndarray:
        """3x3: a native plane pixel ``[row, col, 1]`` to atlas micrometres."""
        return self.plane.affine[:-1] @ SWAP

    def place(self, native: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Native atlas-plane points ``(..., 2)`` as atlas micrometres
        ``(..., 3)`` (NaN outside the atlas volume) and atlas ids ``(...)``
        (the plane's nearest pixel, 0 outside), as the maps, the pictures'
        labels layer and a script's ``to_atlas_um`` give them."""
        um = self.plane.index_to_physical(native)
        inside = self.volume.contains(um)
        um[~inside] = np.nan
        ids = np.asarray(self.plane.values(native, order=0, fill=0), dtype=np.uint32)
        ids[~inside] = 0
        return um, ids

    def pixel_to_atlas_um(self, size: tuple[int, int] | None = None) -> np.ndarray:
        """3x3: a pixel ``[row, col, 1]`` of the file (or of its resize to
        *size*, width and height) -> atlas micrometres, the linear placement."""
        to_native = np.linalg.inv(self.atlas_to_fit) @ self.grid(size).affine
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


def stored_params(section: Section) -> tuple[float, ...]:
    """The section's six stored numbers (the identity without a transform)."""
    transform = section.transform
    params = IDENTITY_PARAMS if transform is None else transform.params
    return tuple(float(v) for v in params)


def placement_problem(state: Stack, section: Section) -> str | None:
    """Why *section* has no linear map yet (None: it has one). A section
    without a transform is placed by the identity, as its pictures show it."""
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


def placed_sections(state: Stack) -> list[Section]:
    """The sections that have a linear map (:func:`placement_problem`), in
    the stack's order."""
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


def _frame_key(state: Stack, workspace: Workspace, record: Section) -> tuple[Any, ...]:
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
        json.dumps(settings.host_preprocessing, sort_keys=True, default=str),
    )


_FRAME_LOCK = threading.Lock()


def section_frame(state: Stack, workspace: Workspace, record: Section) -> SectionFrame:
    """The section's linear frame (``ValueError`` when it has none:
    :func:`placement_problem`). Memoized on the workspace
    (``Workspace.frame_cache``: one frame per section, at the key of
    everything it depends on; bounded, ``FRAME_CACHE_SECTIONS``)."""
    problem = placement_problem(state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    settings = workspace.settings
    if state.atlas != settings.atlas or state.plane != settings.plane:
        raise ValueError("State and workspace disagree about the atlas or plane")
    key = _frame_key(state, workspace, record)
    cache = workspace.frame_cache
    with _FRAME_LOCK:
        held = cache.get(record.id)
        if held is not None and held[0] == key:
            cache.move_to_end(record.id)
            return cast(SectionFrame, held[1])
    frame = _section_frame(state, workspace, record)
    with _FRAME_LOCK:
        cache[record.id] = (key, frame)
        cache.move_to_end(record.id)
        while len(cache) > FRAME_CACHE_SECTIONS:
            cache.popitem(last=False)
    return frame


@dataclass(frozen=True)
class RenderSizes:
    """The sizes one section file is mapped through (:func:`render_sizes`):
    the file, its working copy (``working_factor`` file pixels per working
    pixel), the unturned :data:`PREVIEW_LONG_EDGE` render the six stored
    numbers are normalized against (before the quarter turn), and
    ``render_scale``, file pixels per render pixel along x."""

    file_size: tuple[int, int]
    working_size: tuple[int, int]
    working_factor: float
    unturned_render: tuple[int, int]
    render_scale: float


def render_sizes(workspace: Workspace, section_id: str) -> RenderSizes:
    """The section file's sizes (see :class:`RenderSizes`), from the file
    header when it can (nothing decoded), else from its working copy."""
    from PIL import Image

    path = workspace.image_path(section_id)
    with Image.open(path) as handle:
        file_size = (int(handle.size[0]), int(handle.size[1]))
    cached = workspace.source_cache.get(section_id)
    if cached is not None:
        working, factor = (int(cached[0].size[0]), int(cached[0].size[1])), float(cached[1])
    else:
        pages = workspace.settings.host_preprocessing is not None
        found = working_size(path, pages=pages)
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


def _section_frame(state: Stack, workspace: Workspace, record: Section) -> SectionFrame:
    from langslice.core.pictures.layers import atlas_facts

    sizes = render_sizes(workspace, record.id)
    file_size, working, factor = sizes.file_size, sizes.working_size, sizes.working_factor
    unturned_render, render_scale = sizes.unturned_render, sizes.render_scale
    file_um, source = workspace.calibration(record.id)
    if file_um is not None:
        render_um = float(file_um) * render_scale
    else:
        from langslice.core.fits.affine import calibrate

        working_frame = render_slice(workspace, record, long_edge=PREVIEW_LONG_EDGE)
        render_um, source = calibrate(state, workspace, record, working_frame)
        file_um = render_um / render_scale
    if not np.isfinite(render_um) or render_um <= 0:
        raise ValueError(f"{record.id}: the pixel size must be finite and positive")
    rotation = int(record.rotation_deg)
    render_size = turned(unturned_render, rotation)
    fit_size = turned(prepared_size(working, max_long_edge=FIT_LONG_EDGE), rotation)
    plane = state.plane
    position = record.position_mm
    atlas = workspace.atlas
    atlas_to_render, geometry = linear_placement_matrix(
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
        fit_size=fit_size,
        render_size=render_size,
        render_um_per_px=float(render_um),
        file_um_per_px=float(file_um),
        calibration_source=str(source or ""),
        cut=PlaneCut(state.plane, position, record.pitch_deg, record.yaw_deg),
        rotation_deg=rotation,
        flip=bool(record.flip),
        atlas_to_fit=pixel_center_map(render_size, fit_size) @ atlas_to_render,
        plane=plane_image(on_plane.pixel_to_um("xy"), np.asarray(geometry.annotation)),
        volume=volume_grid(facts["shape"], facts["resolution_um"]),
        atlas=facts,
    )


POINT_ROW = 1024


def point_rows(values: np.ndarray) -> np.ndarray:
    """A 1-D array of point coordinates laid out as rows of :data:`POINT_ROW`
    (the last padded with its last value), for a 2-D sampler; ``[:n]`` of
    the result's ravel gives the points back."""
    flat = np.ravel(np.asarray(values, dtype=np.float64))
    pad = (-len(flat)) % POINT_ROW if len(flat) > POINT_ROW else 0
    if pad:
        flat = np.concatenate([flat, np.full(pad, flat[-1])])
    return flat.reshape(-1, min(len(flat), POINT_ROW) or 1)


@dataclass(frozen=True)
class SectionMaps:
    """One section's maps on one grid (the file resized to ``grid_size``).

    ``coords`` (rows, cols, 3) float32 atlas micrometres, NaN outside the
    atlas volume; ``labels`` (rows, cols) uint32 atlas ids, 0 there;
    ``residual`` (rows, cols, 2) float32 ``(drow, dcol)`` in grid pixels, None
    without a deformation, such that ``coords[r, c] =
    pixel_to_atlas_um @ [r + drow, c + dcol, 1]``.
    """

    section_id: str
    grid_size: tuple[int, int]
    full_resolution: bool
    um_per_px: float
    pixel_to_atlas_um: np.ndarray
    coords: np.ndarray
    labels: np.ndarray
    residual: np.ndarray | None


def section_maps(
    workspace: Workspace,
    frame: SectionFrame,
    warp: DeformableRecord | None,
    *,
    full_resolution: bool = False,
) -> SectionMaps:
    """The section's coordinate, label and residual maps (see
    :class:`SectionMaps`) on its working copy's grid (what every picture is
    drawn from), or with *full_resolution* on the file's own pixels."""
    size = frame.file_size if full_resolution else frame.working_size
    width, height = int(size[0]), int(size[1])
    grid = frame.grid((width, height))
    to_native = frame.to_native(warp) @ AffineTransform(grid.affine)
    back = (frame.to_native() @ AffineTransform(grid.affine)).inverse()
    coords = np.full((height, width, 3), np.nan, dtype=np.float32)
    labels = np.zeros((height, width), dtype=np.uint32)
    residual = np.zeros((height, width, 2), dtype=np.float32) if warp is not None else None
    for r0 in range(0, height, BLOCK_ROWS):
        r1 = min(height, r0 + BLOCK_ROWS)
        index = grid.index_grid(r0, r1)
        native = to_native.transform_points(index)
        coords[r0:r1], labels[r0:r1] = frame.place(native)
        if residual is not None:
            moved = back.transform_points(native) - index
            residual[r0:r1] = moved[..., ::-1].astype(np.float32)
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
    """Lay out the section points of VisuAlign markers over an image.

    Parameters
    ----------
    size
        The image's ``(width, height)`` in pixels.
    divisions
        Steps along the long edge (fewer when a step would be shorter
        than :data:`MARKER_MIN_SPACING_PX`).

    Returns
    -------
    x, y : numpy.ndarray
        Flat arrays of continuous pixel coordinates (top-left corner at
        0): a grid from :data:`MARKER_MARGIN_PX` outside the image on
        every side, each point moved by up to :data:`MARKER_JITTER` of a
        step (the same every call), the outline's points along it only.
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
    """Make VisuAlign markers of a section's deformation.

    Parameters
    ----------
    frame
        The section's linear placement.
    warp
        Its applied deformation record.

    Returns
    -------
    list of list of float
        ``[x, y, nx, ny]`` per point of :func:`marker_grid`, in the file's
        continuous pixel coordinates (the top-left corner at 0; a pixel
        centre at index + 0.5): the section point ``(nx, ny)`` corresponds
        to the point ``(x, y)`` of the linearly anchored atlas plane
        (VisuAlign's direction: its triangulation is built on ``(nx, ny)``
        and maps them to ``(x, y)``, which the anchoring then takes into
        the atlas).

    Raises
    ------
    ValueError
        When a marker is not finite.
    """
    grid_x, grid_y = marker_grid(frame.file_size)
    to_file = AffineTransform(frame.grid().affine)
    native = (frame.to_native(warp) @ to_file).transform_points(
        np.column_stack([grid_x, grid_y]) - 0.5
    )
    linear = (frame.to_native() @ to_file).inverse().transform_points(native)
    markers = np.column_stack([linear + 0.5, grid_x, grid_y])
    if not np.isfinite(markers).all():
        raise ValueError(f"{frame.section_id}: the residual markers are not finite")
    return cast("list[list[float]]", markers.tolist())
