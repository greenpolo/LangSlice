"""A deformation as a record: its fields on the section grid composed onto the record it builds
on, the footprint of the tissue it places and its report.

The live deformations are a full map made elsewhere (:func:`record_from_map`: an engine's
registration, a script's map) and a landmark mesh (``engines/landmarks.py``); both are on the
section grid itself, so a record is built from fields at every section pixel.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from langslice.core.atlas.brain_size import brain_scale
from langslice.core.atlas.planes import ANNOTATION
from langslice.core.atlas.regions import structure_acronyms, ventricle_ids
from langslice.core.geometry.bands import joined
from langslice.core.geometry.inversion import invert_px
from langslice.core.geometry.placement import Placement
from langslice.core.geometry.warp_fields import compose_forward, compose_inverse, sample_field
from langslice.core.jsonable import JsonValue
from langslice.core.stack.deformable_record import (
    FLAG_LIMITS,
    DeformableRecord,
    FitReport,
    InverseGap,
    at_storage_precision,
    diagnose,
    jacobian_determinant,
    region_flags,
)

if TYPE_CHECKING:
    from brainglobe_atlasapi import BrainGlobeAtlas

    from langslice.core.maps.section_maps import SectionFrame


def _pixels(width: int, rows: slice) -> tuple[np.ndarray, np.ndarray]:
    """The row and column of every pixel of *rows*, float64."""
    yy, xx = np.indices((rows.stop - rows.start, width), dtype=np.float64)
    yy += rows.start
    return yy, xx


def _labels_at(
    native: np.ndarray, to_plane: np.ndarray, offset_px: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray:
    """The native plane's ids under every pixel of a grid of *shape*, moved by *offset_px* and
    carried through *to_plane* (3x3), by nearest pixel (0 off it)."""
    height, width = native.shape

    def band(rows: slice) -> np.ndarray:
        yy, xx = _pixels(shape[1], rows)
        if offset_px is not None:
            xx = xx + offset_px[rows, :, 0]
            yy = yy + offset_px[rows, :, 1]
        x, y = (to_plane[k, 0] * xx + to_plane[k, 1] * yy + to_plane[k, 2] for k in range(2))
        ix, iy = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        result = np.zeros(x.shape, dtype=native.dtype)
        result[inside] = native[iy[inside], ix[inside]]
        return result

    return joined(band, shape)


def deformation_record(
    atlas: BrainGlobeAtlas,
    placement: Placement,
    mm_per_px: float,
    forward_mm: np.ndarray,
    inverse_mm: np.ndarray,
    *,
    method: str,
    inverse_source: str,
    facts: dict[str, JsonValue],
    previous: DeformableRecord | None = None,
    landmark_warp: bool = False,
    base_field_mm: np.ndarray | None = None,
    damage: np.ndarray | None = None,
) -> DeformableRecord:
    """The record of a step's *forward_mm* (section to placed atlas) and *inverse_mm* fields
    over *placement* (the section grid at *mm_per_px*, the fields' size), composed onto
    *previous* when given (which must share its grid and placement).

    The footprint is the section pixels the composed warp carries into the annotated atlas,
    less those it carries into *damage* (bool, the native plane's marked damage): the tissue
    the warp places, not the ground beside it or what the cut lost; the damaged regions' own
    flags are left out too. DISPLACEMENT_OUTSIZED counts what the warp adds to what it builds
    on: *base_field_mm* (the composed field it starts from), or nothing for the agent's landmark
    warp (*landmark_warp*), which places tissue where the agent said.
    """
    forward = np.asarray(forward_mm).astype(np.float32)
    height, width = forward.shape[:2]
    mm = float(mm_per_px)
    if previous is not None and (
        previous.section_size != (width, height)
        or not math.isclose(previous.mm_per_px, mm, rel_tol=1e-12)
        or not previous.placement.same(placement)
    ):
        raise ValueError("A sequential step must use its previous record's section and placement")
    if min(placement.on(atlas).grid_shape) < 2:
        raise ValueError("Atlas plane is too small to fit")
    native = placement.on(atlas).sample(ANNOTATION)
    step_inverse = np.asarray(inverse_mm).astype(np.float32)
    if previous is None:
        total, inverse = forward, step_inverse
    else:
        total = compose_forward(forward, previous.field_mm, mm)
        inverse = compose_inverse(step_inverse, previous.inverse_field_mm, mm)
        inverse_source = (
            f"composed: {previous.inverse_source.removeprefix('composed: ')} then {inverse_source}"
        )
    total, inverse = at_storage_precision(total), at_storage_precision(inverse)
    to_plane = placement.pixels_to_plane(mm)
    offset = joined(lambda rows: total[rows] / mm, (height, width))
    warped = _labels_at(native, to_plane, offset, (height, width))
    footprint = warped != 0
    excluded: frozenset[int] = frozenset()
    if damage is not None and damage.any():
        lost = _labels_at(damage.astype(np.uint8), to_plane, offset, (height, width)) != 0
        footprint &= ~lost
        excluded = frozenset(int(i) for i in np.unique(native[damage]) if i != 0)
    scale = brain_scale(atlas)
    acronyms = {int(k): v for k, v in structure_acronyms(atlas, np.unique(native)).items()}
    regions = region_flags(
        jacobian_determinant(total, mm),
        warped,
        _labels_at(native, to_plane, None, (height, width)),
        acronyms,
        min_area_px=FLAG_LIMITS.min_region_area_mm2 * scale**2 / mm**2,
        excluded=excluded,
    )
    fold_fraction, flags = diagnose(
        total,
        mm,
        footprint,
        regions=regions,
        brain_scale=scale,
        base_field_mm=total if landmark_warp else base_field_mm,
    )

    def disagreement(rows: slice) -> np.ndarray:
        yy, xx = _pixels(width, rows)
        moved = np.stack([xx + offset[rows, :, 0], yy + offset[rows, :, 1]], -1)
        gap = total[rows] + sample_field(inverse, moved)
        return np.linalg.norm(gap, axis=-1)[footprint[rows]]

    error = joined(disagreement, (height, width))
    return DeformableRecord(
        placement=placement,
        mm_per_px=mm,
        field_mm=total,
        inverse_field_mm=inverse,
        footprint=footprint,
        report=FitReport(
            fold_fraction=fold_fraction,
            flags=tuple(flags),
            inverse_consistency_mm=InverseGap(
                p99=float(np.percentile(error, 99)) if error.size else 0.0,
                max=float(error.max()) if error.size else 0.0,
            ),
        ),
        method=method,
        inverse_source=inverse_source,
        facts=facts,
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


def residual_mm(frame: SectionFrame, native_xy: np.ndarray) -> np.ndarray:
    """A full map *native_xy* (fixed image grid pixel centres to native atlas pixels) as the
    displacement field over *frame*'s linear placement that a record stores, mm."""
    return residual_px(frame.placement, frame.spacing_mm, native_xy) * frame.spacing_mm


def record_from_map(
    atlas: BrainGlobeAtlas,
    frame: SectionFrame,
    native_xy: np.ndarray,
    *,
    method: str,
    facts: dict[str, JsonValue],
    inverse_xy: np.ndarray | None = None,
    base_field_mm: np.ndarray | None = None,
    damage: np.ndarray | None = None,
) -> DeformableRecord:
    """The record of a full map made elsewhere, on the fixed image grid of *frame*.

    *native_xy* ``(H, W, 2)`` gives, for each pixel centre ``(x, y)`` of the grid, the native
    atlas-plane pixel it corresponds to; it is stored as every record is, a residual over the
    frame's linear placement. Its inverse is *inverse_xy* when the method that made the map has
    it (for each pixel centre, the grid point the map carries to where the placement puts that
    centre), else the fixed-point inversion :func:`~langslice.core.geometry.inversion.invert_px`
    makes (either one's error is the report's ``inverse_consistency_mm``). *base_field_mm* and
    *damage* are :func:`deformation_record`'s.
    """
    mm = float(frame.spacing_mm)
    forward_px = residual_px(frame.placement, mm, native_xy)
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
        frame.placement,
        mm,
        forward_px * mm,
        inverse_px * mm,
        method=method,
        inverse_source=source,
        facts=facts,
        base_field_mm=base_field_mm,
        damage=damage,
    )
