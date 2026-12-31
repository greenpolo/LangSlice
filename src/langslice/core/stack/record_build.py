"""A deformation as a record: its fields on the section grid composed onto the record it builds
on, the atlas labels under it, the footprint of the tissue it places and the plausibility report.

The live deformations are a full map made elsewhere (:func:`record_from_native_map`: an
engine's registration, a script's map) and a landmark mesh (``engines/landmarks.py``); both are on
the section grid itself, so a record is built from fields at every section pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from langslice.core.atlas.brain_size import brain_scale
from langslice.core.atlas.regions import structure_acronyms, ventricle_ids
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.geometry.bands import joined
from langslice.core.geometry.inversion import invert_px
from langslice.core.geometry.placement import Placement
from langslice.core.space import atlas_space_context
from langslice.core.stack.deformable_record import DeformableRecord, diagnose
from langslice.core.stack.ome_warp import at_storage_precision
from langslice.core.stack.record_fields import compose_forward, compose_inverse, sample_field


@dataclass(frozen=True)
class Fields:
    """A deformation step on the section grid: ``forward_mm`` (section to placed atlas) and
    ``inverse_mm`` (placed atlas to section), ``(rows, cols, 2)`` ``(dx, dy)`` millimetres;
    ``inverse_source`` how the inverse was made; and what the record keeps of its engine:
    ``engine`` (its name), ``engine_version``, ``native_parameters`` (its settings in its own
    units) and ``runtime_s``."""

    forward_mm: np.ndarray
    inverse_mm: np.ndarray
    inverse_source: str
    engine: str
    engine_version: str = ""
    native_parameters: dict[str, Any] | None = None
    runtime_s: float = 0.0


def _native_coords(
    to_plane: np.ndarray, offset_px: np.ndarray | None, shape: tuple[int, int], rows: slice
) -> tuple[np.ndarray, np.ndarray]:
    """Native atlas ``x`` and ``y`` of every pixel of *rows* of a grid of *shape* (moved by
    *offset_px*, the whole grid's) through *to_plane* (3x3)."""
    yy, xx = _pixels(shape[1], rows)
    if offset_px is not None:
        xx = xx + offset_px[rows, :, 0]
        yy = yy + offset_px[rows, :, 1]
    x, y = (to_plane[k, 0] * xx + to_plane[k, 1] * yy + to_plane[k, 2] for k in range(2))
    return x, y


def _pixels(width: int, rows: slice) -> tuple[np.ndarray, np.ndarray]:
    """The row and column of every pixel of *rows*, float64."""
    yy, xx = np.indices((rows.stop - rows.start, width), dtype=np.float64)
    yy += rows.start
    return yy, xx


def _labels_at(
    native: np.ndarray, to_plane: np.ndarray, offset_px: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray:
    """The native plane's ids under every pixel of a grid of *shape* (:func:`_native_coords`), by
    nearest pixel (0 off it)."""
    height, width = native.shape

    def band(rows: slice) -> np.ndarray:
        x, y = _native_coords(to_plane, offset_px, shape, rows)
        ix, iy = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        result = np.zeros(x.shape, dtype=native.dtype)
        result[inside] = native[iy[inside], ix[inside]]
        return result

    return joined(band, shape)


def _atlas_facts(atlas: Any, placement: Placement, native: np.ndarray) -> dict[str, Any]:
    plane = placement.on(atlas)
    if min(plane.grid_shape) < 2:
        raise ValueError("Atlas plane is too small to fit")
    context = atlas_space_context(atlas)
    return {
        "atlas_name": str(atlas.atlas_name),
        "orientation": context.orientation,
        "resolution_um": list(context.resolution_um),
        "native_size": [int(native.shape[1]), int(native.shape[0])],
        "native_to_volume_index": plane.pixel_to_index().tolist(),
        "native_to_volume_note": (
            "rows = atlas volume axes in the atlas's own order; volume_index = "
            "M[:, 0] * native_x + M[:, 1] * native_y + M[:, 2]"
        ),
    }


def deformation_record(
    atlas: Any,
    placement: Placement,
    mm_per_px: float,
    fields: Fields,
    *,
    previous: DeformableRecord | None = None,
    landmark_warp: bool = False,
    base_field_mm: np.ndarray | None = None,
    damage: np.ndarray | None = None,
) -> DeformableRecord:
    """The record of *fields* over *placement* (the section grid at *mm_per_px*, the fields'
    size), composed onto *previous* when given (which must share its grid and placement): the
    labels under the composed warp, its footprint and the report (:func:`diagnose`), the
    composed inverse's consistency.

    The footprint is the section pixels the composed warp carries into the annotated atlas,
    less those it carries into *damage* (bool, the native plane's marked damage): the tissue
    the warp places, not the ground beside it or what the cut lost; the damaged regions' own
    flags are left out too. DISPLACEMENT_OUTSIZED counts what the warp adds to what it builds
    on: *base_field_mm* (the composed field it starts from), or nothing for the agent's landmark
    warp (*landmark_warp*), which places tissue where the agent said.
    """
    forward = np.asarray(fields.forward_mm).astype(np.float32)
    height, width = forward.shape[:2]
    size = (width, height)
    mm = float(mm_per_px)
    if previous is not None and (
        tuple(previous.section_size) != size
        or not math.isclose(previous.mm_per_px, mm, rel_tol=1e-12)
        or not previous.placement.same(placement)
    ):
        raise ValueError("A sequential step must use its previous record's section and placement")
    scale = brain_scale(atlas)
    native = placement.on(atlas).sample(ANNOTATION)
    acronyms = {int(k): v for k, v in structure_acronyms(atlas, np.unique(native)).items()}
    inverse_step = np.asarray(fields.inverse_mm).astype(np.float32)
    if previous is None:
        total, inverse = forward, inverse_step
    else:
        assert previous.inverse_field_mm is not None
        total = compose_forward(forward, at_storage_precision(previous.field_mm), mm)
        inverse = compose_inverse(inverse_step, at_storage_precision(previous.inverse_field_mm), mm)
    to_plane = placement.pixels_to_plane(mm)
    offset = joined(lambda rows: total[rows] / mm, (height, width))
    warped = _labels_at(native, to_plane, offset, (height, width))
    placed = _labels_at(native, to_plane, None, (height, width))
    footprint = warped != 0
    excluded: frozenset[int] = frozenset()
    if damage is not None and damage.any():
        lost = _labels_at(damage.astype(np.uint8), to_plane, offset, (height, width)) != 0
        footprint &= ~lost
        excluded = frozenset(int(i) for i in np.unique(native[damage]) if i != 0)
    diagnostics = diagnose(
        total,
        mm,
        warped,
        placed,
        footprint,
        ventricles=ventricle_ids(atlas),
        excluded=excluded,
        acronyms=acronyms,
        brain_scale=scale,
        base_field_mm=total if landmark_warp else base_field_mm,
    )

    def disagreement(rows: slice) -> np.ndarray:
        yy, xx = _pixels(width, rows)
        moved = np.stack([xx + offset[rows, :, 0], yy + offset[rows, :, 1]], -1)
        gap = total[rows] + sample_field(inverse, moved)
        return np.linalg.norm(gap, axis=-1)[footprint[rows]]

    error = joined(disagreement, (height, width))
    diagnostics["inverse_consistency_mm"] = {
        "p99": float(np.percentile(error, 99)) if error.size else 0.0,
        "max": float(error.max()) if error.size else 0.0,
    }
    inverse_source = fields.inverse_source
    if previous is not None:
        earlier = previous.inverse_source.removeprefix("composed: ")
        inverse_source = f"composed: {earlier} then {fields.inverse_source}"
    return DeformableRecord(
        placement=placement,
        mm_per_px=mm,
        section_size=size,
        settings=None,
        field_mm=total.astype(np.float32),
        inverse_field_mm=inverse.astype(np.float32),
        inverse_source=inverse_source,
        labels=warped.astype(native.dtype),
        footprint=footprint,
        excluded_ids=sorted(excluded),
        engine={
            "name": fields.engine,
            "version": fields.engine_version,
            "runtime_s": fields.runtime_s,
            "native_parameters": dict(fields.native_parameters or {}),
            "working_grid": {
                "size": list(size),
                "spacing_mm": [mm, mm],
                "origin_mm": [0.0, 0.0],
            },
            "step_details": {},
        },
        diagnostics=diagnostics,
        atlas=_atlas_facts(atlas, placement, native),
        step=0 if previous is None else previous.step + 1,
        parent=previous,
    )


def residual_px(placement: Placement, mm_per_px: float, native_xy: np.ndarray) -> np.ndarray:
    """A full map *native_xy* ``(H, W, 2)`` (section grid pixel centres at *mm_per_px* to native
    atlas-plane pixels) as the displacement over *placement*, section grid pixels."""
    native = np.asarray(native_xy, dtype=np.float64)
    height, width = native.shape[:2]
    matrix = placement.plane_to_pixels(float(mm_per_px))

    def residual(rows: slice) -> np.ndarray:
        yy, xx = _pixels(width, rows)
        nx, ny = native[rows, :, 0], native[rows, :, 1]
        return np.stack(
            [
                matrix[0, 0] * nx + matrix[0, 1] * ny + matrix[0, 2] - xx,
                matrix[1, 0] * nx + matrix[1, 1] * ny + matrix[1, 2] - yy,
            ],
            axis=-1,
        )

    return joined(residual, (height, width))


def record_from_native_map(
    atlas: Any,
    placement: Placement,
    mm_per_px: float,
    native_xy: np.ndarray,
    *,
    engine: str,
    engine_version: str = "",
    native_parameters: dict[str, Any] | None = None,
    inverse_xy: np.ndarray | None = None,
    base_field_mm: np.ndarray | None = None,
    damage: np.ndarray | None = None,
) -> DeformableRecord:
    """The record of a full map made elsewhere: *native_xy* ``(H, W, 2)`` gives, for each pixel
    centre ``(x, y)`` of the section grid at *mm_per_px*, the native atlas-plane pixel it
    corresponds to. Stored as every record is, a residual over *placement*. Its inverse is
    *inverse_xy* when the method that made the map has it (for each section grid pixel centre,
    the section grid point the map carries to where *placement* puts that centre), else the
    fixed-point inversion :func:`~langslice.core.geometry.inversion.invert_px` makes (either
    one's error is the record's ``inverse_consistency_mm``). *base_field_mm* and *damage* are
    :func:`deformation_record`'s."""
    mm = float(mm_per_px)
    forward_px = residual_px(placement, mm, native_xy)
    height, width = forward_px.shape[:2]
    if inverse_xy is None:
        inverse_px = invert_px(forward_px, -forward_px)
        source = "fixed-point inversion of the supplied map"
    else:
        yy, xx = np.indices((height, width), dtype=np.float64)
        inverse_px = np.asarray(inverse_xy, dtype=np.float64) - np.stack([xx, yy], axis=-1)
        source = "the inverse the map's method supplied"
    return deformation_record(
        atlas,
        placement,
        mm,
        Fields(
            forward_mm=(forward_px * mm).astype(np.float32),
            inverse_mm=(inverse_px * mm).astype(np.float32),
            inverse_source=source,
            engine=engine,
            engine_version=engine_version,
            native_parameters=native_parameters,
        ),
        base_field_mm=base_field_mm,
        damage=damage,
    )
