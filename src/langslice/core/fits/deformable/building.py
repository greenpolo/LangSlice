"""How a deformation becomes a record: an engine's field, a landmark mesh, a map.

:class:`PreparedFit` is one fit as an engine is handed it (the placed atlas
plane on the section's working grid, :class:`EngineInputs`) and
:func:`finish_fit` turns the :class:`EngineResult` back into a
:class:`~langslice.core.fits.deformable.record.DeformableRecord`, composed
onto the deformation it was fitted on top of, its inverse checked. A warp no
engine computes (:func:`prepare_warp`, the landmark triangulation's) and a
whole map made elsewhere (:func:`warp_from_native_map`) end the same way.
Which images and masks a stain fit reads is the engines' own
(:func:`langslice.engines._shared.stain.prepare_fit`).

Every distance is the adult mouse brain's times the atlas's brain scale
(:func:`langslice.core.atlas.brain_size.brain_scale`, 1.0 for the adult CCFv3
brain), the working grid's micrometres included (``settings`` module text).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from langslice.core.atlas.brain_size import brain_scale
from langslice.core.atlas.regions import structure_acronyms, ventricle_ids
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.fits.deformable.fields import (
    INVERSE_ITERATIONS,
    INVERSE_RELAXATION,
    EngineStep,
    carry_to_section,
    compose_forward,
    compose_inverse,
    sample_field,
)
from langslice.core.fits.deformable.geometry import (
    Placement,
    WorkingGrid,
    sample_native,
)
from langslice.core.fits.deformable.masks import (
    MASK_MARGIN_MM,
    dilate,
)
from langslice.core.fits.deformable.ome_warp import at_storage_precision
from langslice.core.fits.deformable.record import (
    DeformableRecord,
    diagnose,
    landmark_base_field,
)
from langslice.core.fits.deformable.settings import (
    DETAIL,
    FitSettings,
)
from langslice.core.space import atlas_space_context


@dataclass
class PreparedFit:
    """Everything a fit needs, with the engine's part as plain arrays. A warp no
    engine computes (:func:`prepare_warp`) has no *settings* and no *inputs*."""

    settings: FitSettings | None
    placement: Placement
    grid: WorkingGrid
    inputs: EngineInputs | None
    native: np.ndarray
    footprint: np.ndarray
    excluded: frozenset[int]
    ventricles: frozenset[int]
    atlas_meta: dict[str, Any]
    previous: DeformableRecord | None = None
    details: dict[str, Any] = field(default_factory=dict)
    excluded_mask: np.ndarray | None = None
    step_weight: np.ndarray | None = None
    brain_scale: float = 1.0


@dataclass
class CandidateFailure:
    """A candidate whose engine raised; the other candidates still return."""

    settings: FitSettings
    error: str


def remap(image: np.ndarray, offset_px: np.ndarray, *, nearest: bool = False) -> np.ndarray:
    """Sample *image* at q + offset_px(q) (pixels), outside = 0."""
    height, width = image.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    return cv2.remap(
        image.astype(np.float64 if nearest else np.float32),
        (xx + offset_px[..., 0]).astype(np.float32),
        (yy + offset_px[..., 1]).astype(np.float32),
        cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(image.dtype)


def _native_coords(
    matrix: np.ndarray, offset_px: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray:
    """Native atlas coords of every pixel q (+ offset) through inverse(*matrix*)."""
    yy, xx = np.indices(shape, dtype=np.float64)
    if offset_px is not None:
        xx = xx + offset_px[..., 0]
        yy = yy + offset_px[..., 1]
    inverse = np.linalg.inv(matrix)
    return np.stack(
        [inverse[k, 0] * xx + inverse[k, 1] * yy + inverse[k, 2] for k in range(2)], axis=-1
    )


def _atlas_meta(atlas: Any, placement: Placement, native: np.ndarray) -> dict[str, Any]:
    plane = placement.on(atlas)
    if min(plane.grid_shape) < 2:
        raise ValueError("Atlas plane is too small to fit")
    matrix = plane.pixel_to_index()
    context = atlas_space_context(atlas)
    return {
        "atlas_name": str(getattr(atlas, "atlas_name", placement.atlas_name)),
        "orientation": context.orientation,
        "resolution_um": list(context.resolution_um),
        "native_size": [int(native.shape[1]), int(native.shape[0])],
        "native_to_volume_index": matrix.tolist(),
        "native_to_volume_note": (
            "rows = atlas volume axes in the atlas's own order; volume_index = "
            "M[:, 0] * native_x + M[:, 1] * native_y + M[:, 2]"
        ),
    }


def _invert_step(field_px: np.ndarray, guess_px: np.ndarray) -> np.ndarray:
    """v with v(q) = -w(q + v(q)) for a step w (section pixels): damped fixed point
    from *guess_px*."""
    height, width = field_px.shape[:2]
    yy, xx = np.indices((height, width), dtype=np.float32)
    channels = [np.ascontiguousarray(field_px[..., k], dtype=np.float32) for k in range(2)]
    inverse = guess_px.astype(np.float32).copy()
    for _ in range(INVERSE_ITERATIONS):
        mx, my = xx + inverse[..., 0], yy + inverse[..., 1]
        sampled = np.stack(
            [
                cv2.remap(c, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for c in channels
            ],
            -1,
        )
        inverse += INVERSE_RELAXATION * (-sampled - inverse)
    return inverse


def prepare_warp(
    atlas: Any,
    placement: Placement,
    size: tuple[int, int],
    detail: str,
    *,
    previous: DeformableRecord | None = None,
) -> PreparedFit:
    """What :func:`finish_fit` reads for a warp no engine computes (the
    landmark warp): the native plane, the placed atlas footprint (as a
    :func:`prepare_fit` at *detail* has it), the ventricles and the atlas
    facts. No images, masks or settings: nothing excluded, no details."""
    scale = brain_scale(atlas)
    grid, native, _coords, _current, footprint = placed_atlas(
        atlas, placement, size, detail, previous, scale
    )
    return PreparedFit(
        settings=None,
        placement=placement,
        grid=grid,
        inputs=None,
        native=native,
        footprint=on_section(footprint, size),
        excluded=frozenset(),
        ventricles=ventricle_ids(atlas),
        atlas_meta=atlas_record(atlas, placement, native),
        previous=previous,
        brain_scale=scale,
    )


def warp_from_native_map(
    atlas: Any,
    placement: Placement,
    native_xy: np.ndarray,
    detail: str,
    *,
    engine: str,
    engine_version: str = "",
    native_parameters: dict[str, Any] | None = None,
    runtime_s: float = 0.0,
) -> DeformableRecord:
    """The record of a full map made elsewhere: *native_xy* ``(H, W, 2)``
    gives, for each pixel centre ``(x, y)`` of the section grid *placement*
    refers to, the native atlas-plane pixel ``(x, y)`` it corresponds to.

    Stored as every record is, a residual over *placement*: ``field_mm =
    (atlas_to_section @ native - pixel) * mm_per_px``, so ``native =
    inverse(atlas_to_section) @ (pixel + field_mm / mm_per_px)`` gives the map
    back. The inverse field is the fixed-point inversion :func:`_invert_step`
    makes of a tapered step (its error is the record's
    ``inverse_consistency_mm``). Labels, footprint and diagnostics as
    :func:`finish_fit` makes them for any warp (:func:`prepare_warp` at
    *detail*); ``engine["name"]`` is *engine*."""
    native = np.asarray(native_xy, dtype=np.float64)
    height, width = native.shape[:2]
    size = (width, height)
    mm = placement.section_mm_per_px
    matrix = placement.atlas_to_section
    yy, xx = np.indices((height, width), dtype=np.float64)
    nx, ny = native[..., 0], native[..., 1]
    forward_px = np.stack(
        [
            matrix[0, 0] * nx + matrix[0, 1] * ny + matrix[0, 2] - xx,
            matrix[1, 0] * nx + matrix[1, 1] * ny + matrix[1, 2] - yy,
        ],
        axis=-1,
    )
    inverse_px = _invert_step(forward_px, -forward_px)
    prepared = prepare_warp(atlas, placement, size, detail)
    prepared.grid = WorkingGrid(size, mm, size)
    record = finish_fit(
        prepared,
        EngineResult(
            field_mm=(forward_px * mm).astype(np.float32),
            inverse_field_mm=(inverse_px * mm).astype(np.float32),
            inverse_source="fixed-point inversion of the supplied map",
            native_parameters=dict(native_parameters or {}),
            runtime_s=float(runtime_s),
            engine_version=engine_version,
        ),
    )
    record.engine["name"] = engine
    return record


def previous_offset(grid: WorkingGrid, previous: DeformableRecord | None) -> np.ndarray | None:
    """Where *previous* left the atlas on the working grid, in pixels (None: placed)."""
    if previous is None:
        return None
    prev_w = cv2.resize(previous.field_mm, grid.size, interpolation=cv2.INTER_LINEAR)
    return np.stack(
        [prev_w[..., 0] / grid.spacing_mm[0], prev_w[..., 1] / grid.spacing_mm[1]], axis=-1
    )


def placed_atlas(
    atlas: Any,
    placement: Placement,
    size: tuple[int, int],
    detail: str,
    previous: DeformableRecord | None,
    scale: float,
) -> tuple[WorkingGrid, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(grid, native labels, working-grid native coordinates, labels there,
    footprint)``: the atlas's current frame on the working grid of *detail*
    times the brain *scale* (placed, or where *previous* left it) and its
    footprint widened by :data:`MASK_MARGIN_MM` times *scale*, on that grid."""
    if previous is not None and (
        tuple(previous.section_size) != tuple(size)
        or previous.placement.to_dict() != placement.to_dict()
    ):
        raise ValueError("A sequential step must use its previous record's section and placement")
    grid = WorkingGrid.for_section(
        size, placement.section_mm_per_px, DETAIL[detail].working_um * scale / 1000
    )
    native = placement.on(atlas).sample(ANNOTATION)
    atlas_to_working = grid.section_to_working @ placement.atlas_to_section
    working_coords = _native_coords(
        atlas_to_working, previous_offset(grid, previous), (grid.size[1], grid.size[0])
    )
    current = sample_native(native, working_coords)
    footprint = dilate(current != 0, MASK_MARGIN_MM * scale / float(np.mean(grid.spacing_mm)))
    return grid, native, working_coords, current, footprint


def on_section(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def atlas_record(atlas: Any, placement: Placement, native: np.ndarray) -> dict[str, Any]:
    return {
        **_atlas_meta(atlas, placement, native),
        "acronyms": {str(k): v for k, v in structure_acronyms(atlas, np.unique(native)).items()},
    }


def finish_fit(
    prepared: PreparedFit,
    result: EngineResult,
    *,
    landmark_warp: bool = False,
) -> DeformableRecord:
    """Interpolate the engine's fields to the section, compose, label and diagnose.

    DISPLACEMENT_OUTSIZED counts only what the dense fits add beyond the
    agent's landmark warp: *landmark_warp* marks this record as that warp
    (nothing added, so it never raises the flag); otherwise a chain holding a
    landmark application is measured from the latest one."""
    grid = prepared.grid
    mm = prepared.placement.section_mm_per_px
    width, height = grid.section_size
    step = EngineStep(grid, result.field_mm, result.inverse_field_mm)
    step_field, step_inverse = carry_to_section(step)
    if prepared.step_weight is not None:
        weight = prepared.step_weight[..., None]
        step_field = (step_field * weight).astype(np.float32)
        guess = step_inverse * weight / mm
        inverse_px = _invert_step(step_field / mm, guess)
        step_inverse = (inverse_px * mm).astype(np.float32)
    yy, xx = np.indices((height, width), dtype=np.float64)
    previous = prepared.previous
    if previous is None:
        total, inverse = step_field, step_inverse
    else:
        assert previous.inverse_field_mm is not None
        parent_mm = at_storage_precision(previous.field_mm)
        parent_inverse_mm = at_storage_precision(previous.inverse_field_mm)
        total = compose_forward(step_field, parent_mm, mm)
        inverse = compose_inverse(step_inverse, parent_inverse_mm, mm)
    offset = np.stack([total[..., 0] / mm, total[..., 1] / mm], axis=-1)
    warped = sample_native(
        prepared.native,
        _native_coords(prepared.placement.atlas_to_section, offset, (height, width)),
    )
    placed = sample_native(
        prepared.native, _native_coords(prepared.placement.atlas_to_section, None, (height, width))
    )
    acronyms = {int(k): v for k, v in prepared.atlas_meta["acronyms"].items()}
    diag_warped, diag_placed = warped, placed
    if prepared.excluded_mask is not None and prepared.excluded_mask.any():
        kept_native = np.where(prepared.excluded_mask, 0, prepared.native)
        diag_warped = sample_native(
            kept_native,
            _native_coords(prepared.placement.atlas_to_section, offset, (height, width)),
        )
        diag_placed = sample_native(
            kept_native, _native_coords(prepared.placement.atlas_to_section, None, (height, width))
        )
    diagnostics = diagnose(
        total,
        mm,
        diag_warped,
        diag_placed,
        prepared.footprint,
        ventricles=prepared.ventricles,
        excluded=prepared.excluded,
        acronyms=acronyms,
        brain_scale=prepared.brain_scale,
        base_field_mm=total if landmark_warp else landmark_base_field(previous),
    )
    moved = np.stack([xx + offset[..., 0], yy + offset[..., 1]], -1)
    back = sample_field(inverse, moved)
    error = np.linalg.norm(total + back, axis=-1)[prepared.footprint]
    diagnostics["inverse_consistency_mm"] = {
        "p99": float(np.percentile(error, 99)) if error.size else 0.0,
        "max": float(error.max()) if error.size else 0.0,
    }
    inverse_source = result.inverse_source
    if previous is not None:
        earlier = previous.inverse_source.removeprefix("composed: ")
        inverse_source = f"composed: {earlier} then {result.inverse_source}"
    engine = {
        "name": prepared.settings.engine if prepared.settings is not None else None,
        "version": result.engine_version,
        "runtime_s": result.runtime_s,
        "native_parameters": result.native_parameters,
        **({"gpu_wait_s": round(result.gpu_wait_s, 1)} if result.gpu_wait_s else {}),
        **({"oom_retries": result.oom_retries} if result.oom_retries else {}),
        "working_grid": {
            "size": list(grid.size),
            "spacing_mm": list(grid.spacing_mm),
            "origin_mm": list(grid.origin_mm),
        },
        "step_details": prepared.details,
    }
    stored_step = None
    if grid.size != grid.section_size and prepared.step_weight is None:
        stored_step = step
    left_out = None
    if result.left_out is not None:
        left_out = on_section(result.left_out, (width, height))
    return DeformableRecord(
        placement=prepared.placement,
        section_size=(width, height),
        settings=prepared.settings,
        field_mm=total.astype(np.float32),
        inverse_field_mm=inverse.astype(np.float32),
        inverse_source=inverse_source,
        labels=warped.astype(prepared.native.dtype),
        footprint=prepared.footprint,
        excluded_ids=sorted(prepared.excluded),
        engine=engine,
        diagnostics=diagnostics,
        atlas={k: v for k, v in prepared.atlas_meta.items() if k != "acronyms"},
        step=0 if previous is None else previous.step + 1,
        parent=previous,
        left_out=left_out,
        stored_step=stored_step,
    )


@dataclass
class EngineInputs:
    """One fit problem on the working grid (all arrays H x W)."""

    fixed: np.ndarray
    moving: np.ndarray
    fixed_mask: np.ndarray
    moving_mask: np.ndarray
    spacing_mm: tuple[float, float]
    origin_mm: tuple[float, float]
    fixed_edges: np.ndarray | None = None
    moving_edges: np.ndarray | None = None
    edge_weight: float = 0.0
    correlation_radius_px: int = 4
    brain_scale: float = 1.0


@dataclass
class EngineResult:
    """Fields are (H, W, 2) [dx, dy] millimetres on the working grid."""

    field_mm: np.ndarray
    inverse_field_mm: np.ndarray
    inverse_source: str
    native_parameters: dict[str, Any]
    runtime_s: float
    engine_version: str
    left_out: np.ndarray | None = None
    gpu_wait_s: float = 0.0
    oom_retries: int = 0
