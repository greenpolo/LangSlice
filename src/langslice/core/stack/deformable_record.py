"""A section's deformation as a record: a folder of ``fields.npz`` (forward and inverse fields
at float16, the footprint) and ``record.json`` (the rest, written last)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from langslice.core.atlas.brain_size import brain_scale
from langslice.core.atlas.planes import ANNOTATION, SlicePlane
from langslice.core.atlas.regions import structure_acronyms
from langslice.core.geometry.bands import in_bands, joined
from langslice.core.geometry.inversion import invert_px
from langslice.core.geometry.placement import Placement
from langslice.core.geometry.warp_fields import compose_forward, compose_inverse, sample_field
from langslice.core.space import Plane
from langslice.core.stack.deformation import FitFlag, FoldsFlag, OutsizedFlag, RegionFlag
from langslice.core.stack.part import Part, Shape
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from brainglobe_atlasapi import BrainGlobeAtlas

    from langslice.core.maps.section_maps import SectionFrame


@dataclass(frozen=True)
class FlagLimits:
    """Where a fit's report raises a flag, for the adult mouse (scaled by the atlas's brain size):
    regions placed on less than *min_region_area_mm2* raise none; FOLDS past *fold_fraction*;
    DISPLACEMENT_OUTSIZED past *outsized_median_mm* median, or a largest past
    *outsized_max_fraction* of the tissue's extent (never under the median's limit). Rough
    biological defaults, reported and never enforced."""

    min_region_area_mm2: float = 0.02
    fold_fraction: float = 0.001
    outsized_max_fraction: float = 0.1
    outsized_median_mm: float = 0.6


FLAG_LIMITS = FlagLimits()
RECORD_VERSION = 4
RECORD_FILE = "record.json"
FIELDS_FILE = "fields.npz"
FIELD_DTYPE = np.float16
JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


def at_storage_precision(field_mm: np.ndarray) -> np.ndarray:
    """*field_mm* as a record keeps it: rounded to float16, as float32."""
    return np.asarray(field_mm).astype(FIELD_DTYPE).astype(np.float32)


def jacobian_determinant(field_mm: np.ndarray, mm_per_px: float) -> np.ndarray:
    """det D(p + u(p)) of the section-to-placed-atlas map, per section pixel."""
    height, width = field_mm.shape[:2]

    def band(rows: slice) -> np.ndarray:
        above, below = min(1, rows.start), min(1, height - rows.stop)
        held = field_mm[rows.start - above : rows.stop + below].astype(np.float64) / mm_per_px
        du_dy, du_dx = np.gradient(held[..., 0])
        dv_dy, dv_dx = np.gradient(held[..., 1])
        determinant = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
        return determinant[above : len(held) - below]

    return joined(band, (height, width))


def displacement_in(field_mm: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    """The length of *field_mm* at each pixel of *footprint*, in the pixels' order."""
    height, width = footprint.shape
    return joined(
        lambda rows: np.linalg.norm(field_mm[rows], axis=-1)[footprint[rows]], (height, width)
    )


def map_folds(xy: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """How a map *xy* ``(H, W, 2)`` folds over *mask* (all pixels without one):
    ``fold_fraction``, the share where its Jacobian determinant is 0 or less, and
    ``min_area_ratio`` / ``max_area_ratio``, a pixel's least and most area against the median."""
    values = np.asarray(xy, dtype=np.float64)
    dx_dy, dx_dx = np.gradient(values[..., 0])
    dy_dy, dy_dx = np.gradient(values[..., 1])
    determinant: np.ndarray = dx_dx * dy_dy - dx_dy * dy_dx
    held = determinant if mask is None else determinant[np.asarray(mask, dtype=bool)]
    if held.size == 0:
        return {"fold_fraction": 0.0, "min_area_ratio": 1.0, "max_area_ratio": 1.0}
    typical = float(np.median(np.abs(held))) or 1.0
    return {
        "fold_fraction": float(np.mean(held <= 0)),
        "min_area_ratio": float(held.min() / typical),
        "max_area_ratio": float(held.max() / typical),
    }


def outsized_flag(
    added_mm: np.ndarray, mm_per_px: float, footprint: np.ndarray, scale: float = 1.0
) -> OutsizedFlag | None:
    """DISPLACEMENT_OUTSIZED when *added_mm* over *footprint* passes :data:`FLAG_LIMITS` (times
    the brain *scale*), else None."""
    magnitude = displacement_in(added_mm, footprint)
    if not magnitude.size:
        return None
    rows, cols = np.nonzero(footprint)
    extent_mm = float(max(rows.max() - rows.min(), cols.max() - cols.min()) + 1) * mm_per_px
    median_limit = FLAG_LIMITS.outsized_median_mm * scale
    max_limit = max(FLAG_LIMITS.outsized_max_fraction * extent_mm, median_limit)
    largest, median = float(magnitude.max()), float(np.median(magnitude))
    if largest <= max_limit and median <= median_limit:
        return None
    return OutsizedFlag(
        max_mm=round(largest, 3),
        median_mm=round(median, 3),
        max_limit_mm=round(max_limit, 3),
        median_limit_mm=round(median_limit, 3),
    )


def region_flags(
    jacobian: np.ndarray,
    warped: np.ndarray,
    placed: np.ndarray,
    acronyms: dict[int, str],
    *,
    min_area_px: float,
    excluded: frozenset[int],
) -> list[FitFlag]:
    """REGION_VANISHED for a region the warp leaves no pixel of, REGION_FOLDED for one whose
    Jacobian determinants sum to 0 or less, over the regions *placed* on at least *min_area_px*
    pixels and not *excluded* (marked damage)."""
    shape = (warped.shape[0], warped.shape[1])
    seen = in_bands(lambda rows: np.union1d(warped[rows], placed[rows]), shape)
    ids = np.unique(np.concatenate(seen))
    ids = ids[ids != 0]
    index_warped = joined(lambda rows: np.searchsorted(ids, warped[rows]), shape)
    valid = warped != 0
    count = np.bincount(index_warped[valid], minlength=len(ids))
    jac_sum = np.bincount(index_warped[valid], weights=jacobian[valid], minlength=len(ids))
    index_placed = joined(lambda rows: np.searchsorted(ids, placed[rows]), shape)
    placed_count = np.bincount(index_placed[placed != 0], minlength=len(ids))
    vanished: list[str] = []
    folded: list[str] = []
    for k, uid in enumerate(int(i) for i in ids):
        if uid in excluded or placed_count[k] < min_area_px:
            continue
        if count[k] == 0:
            vanished.append(acronyms.get(uid, str(uid)))
        elif jac_sum[k] <= 0:
            folded.append(acronyms.get(uid, str(uid)))
    flags: list[FitFlag] = []
    if vanished:
        flags.append(RegionFlag(code="REGION_VANISHED", regions=tuple(vanished)))
    if folded:
        flags.append(RegionFlag(code="REGION_FOLDED", regions=tuple(folded)))
    return flags


def diagnose(
    field_mm: np.ndarray,
    mm_per_px: float,
    footprint: np.ndarray,
    *,
    regions: list[FitFlag],
    scale: float = 1.0,
    base_field_mm: np.ndarray | None = None,
) -> tuple[float, list[FitFlag]]:
    """``(fold fraction, flags)`` of *field_mm* over *footprint*: *regions*, FOLDS, and
    DISPLACEMENT_OUTSIZED on what it adds to *base_field_mm* (the linear placement without)."""
    in_tissue = jacobian_determinant(field_mm, mm_per_px)[footprint]
    fold_fraction = float(np.mean(in_tissue <= 0)) if in_tissue.size else 0.0
    flags = list(regions)
    if fold_fraction > FLAG_LIMITS.fold_fraction:
        flags.append(FoldsFlag(fold_fraction=round(fold_fraction, 5)))
    added = field_mm if base_field_mm is None else field_mm - base_field_mm
    outsized = outsized_flag(added, mm_per_px, footprint, scale)
    return fold_fraction, flags if outsized is None else [*flags, outsized]


class InverseGap(Part):
    """How far the inverse field misses undoing the forward one over the tissue, millimetres."""

    p99: float
    max: float


class FitReport(Part):
    """A record's fold fraction, flags and inverse consistency."""

    fold_fraction: float
    flags: tuple[FitFlag, ...] = ()
    inverse_consistency_mm: InverseGap


class PlacementFacts(Part):
    """A record's linear placement: the plane, the section grid's spacing and the native atlas
    plane to section grid matrix."""

    position_mm: float
    plane: Plane
    pitch_deg: float
    yaw_deg: float
    atlas_to_section: tuple[tuple[float, float, float], ...]
    section_mm_per_px: float

    @classmethod
    def of(cls, placement: Placement, mm_per_px: float) -> PlacementFacts:
        """The facts of *placement* on a grid of *mm_per_px*."""
        to_pixels = placement.plane_to_pixels(mm_per_px)
        return cls(
            position_mm=float(placement.plane.position_mm),
            plane=placement.slicing_plane,
            pitch_deg=float(placement.plane.pitch_deg),
            yaw_deg=float(placement.plane.yaw_deg),
            atlas_to_section=tuple((float(a), float(b), float(c)) for a, b, c in to_pixels),
            section_mm_per_px=float(mm_per_px),
        )

    def placement(self) -> tuple[Placement, float]:
        """``(placement, section mm per pixel)``."""
        plane = SlicePlane(self.position_mm, self.pitch_deg, self.yaw_deg)
        to_pixels = np.asarray(self.atlas_to_section, dtype=np.float64)
        mm = self.section_mm_per_px
        return Placement.from_plane_to_pixels(self.plane, plane, to_pixels, mm), mm


class RecordFile(Shape):
    """``record.json``: the placement, the method, how the inverse was made, the report and
    what the maker recorded (*facts*)."""

    version: Literal[4] = RECORD_VERSION
    placement: PlacementFacts
    method: str
    inverse_source: str
    report: FitReport
    facts: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


@dataclass
class DeformableRecord:
    """A linear placement and the whole deformation over it on the section grid: ``field_mm``
    carries a pixel to the placed atlas, ``inverse_field_mm`` back (``(rows, cols, 2)`` ``(dx,
    dy)`` mm), ``footprint`` is the tissue the warp places."""

    placement: Placement
    mm_per_px: float
    field_mm: np.ndarray
    inverse_field_mm: np.ndarray
    footprint: np.ndarray
    report: FitReport
    method: str
    inverse_source: str
    facts: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])

    @property
    def section_size(self) -> tuple[int, int]:
        """The section grid's ``(width, height)``."""
        height, width = self.field_mm.shape[:2]
        return (int(width), int(height))

    def save(self, directory: Path) -> None:
        """Write the record in *directory*: its fields, then ``record.json`` last."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / RECORD_FILE).unlink(missing_ok=True)
        with atomic_file(directory / FIELDS_FILE) as handle:
            np.savez_compressed(
                handle,
                field=self.field_mm.astype(FIELD_DTYPE),
                inverse=self.inverse_field_mm.astype(FIELD_DTYPE),
                footprint=self.footprint.astype(bool),
            )
        facts = RecordFile(
            placement=PlacementFacts.of(self.placement, self.mm_per_px),
            method=self.method,
            inverse_source=self.inverse_source,
            report=self.report,
            facts=self.facts,
        )
        write_json_atomic(directory / RECORD_FILE, facts.to_json())

    @classmethod
    def load(cls, directory: Path) -> DeformableRecord:
        """The record in *directory*; ``ValueError`` for an unreadable one."""
        try:
            held = RecordFile.model_validate(read_record_json(directory))
            with np.load(directory / FIELDS_FILE, allow_pickle=False) as arrays:
                forward = np.asarray(arrays["field"], dtype=np.float32)
                inverse = np.asarray(arrays["inverse"], dtype=np.float32)
                footprint = np.asarray(arrays["footprint"], dtype=bool)
        except (OSError, KeyError, ValidationError) as exc:
            raise ValueError(f"{directory / RECORD_FILE}: {exc}") from exc
        placement, mm_per_px = held.placement.placement()
        return cls(
            placement,
            mm_per_px,
            forward,
            inverse,
            footprint,
            held.report,
            held.method,
            held.inverse_source,
            held.facts,
        )


def read_record_json(directory: Path) -> dict[str, JsonValue]:
    """A record folder's ``record.json``; ``ValueError`` when it holds no object."""
    try:
        return JSON_OBJECT.validate_json((directory / RECORD_FILE).read_bytes())
    except (OSError, ValidationError) as exc:
        raise ValueError(f"{directory / RECORD_FILE} holds no record: {exc}") from exc


def _pixels(width: int, rows: slice) -> tuple[np.ndarray, np.ndarray]:
    """The row and column of every pixel of *rows*, float64."""
    yy, xx = np.indices((rows.stop - rows.start, width), dtype=np.float64)
    yy += rows.start
    return yy, xx


def _labels_at(
    native: np.ndarray, to_plane: np.ndarray, offset_px: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray:
    """The native plane's ids under every pixel of a grid of *shape* moved by *offset_px* and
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
    """The record of a step's fields over *placement*, composed onto *previous* when given.

    The footprint is the pixels carried into the annotated atlas but not into *damage*.
    DISPLACEMENT_OUTSIZED counts what it adds to *base_field_mm* (nothing for a *landmark_warp*).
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
    total, inverse = forward, np.asarray(inverse_mm).astype(np.float32)
    if previous is not None:
        total = compose_forward(forward, previous.field_mm, mm)
        inverse = compose_inverse(inverse, previous.inverse_field_mm, mm)
        below = previous.inverse_source.removeprefix("composed: ")
        inverse_source = f"composed: {below} then {inverse_source}"
    total, inverse = at_storage_precision(total), at_storage_precision(inverse)
    to_plane = placement.pixels_to_plane(mm)
    offset = joined(lambda rows: total[rows] / mm, (height, width))
    warped = _labels_at(native, to_plane, offset, (height, width))
    footprint = warped != 0
    excluded: frozenset[int] = frozenset()
    if damage is not None and damage.any():
        footprint &= _labels_at(damage.astype(np.uint8), to_plane, offset, (height, width)) == 0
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
    base = total if landmark_warp else base_field_mm
    fold_fraction, flags = diagnose(
        total, mm, footprint, regions=regions, scale=scale, base_field_mm=base
    )

    def disagreement(rows: slice) -> np.ndarray:
        yy, xx = _pixels(width, rows)
        moved = np.stack([xx + offset[rows, :, 0], yy + offset[rows, :, 1]], -1)
        gap = total[rows] + sample_field(inverse, moved)
        return np.linalg.norm(gap, axis=-1)[footprint[rows]]

    error = joined(disagreement, (height, width))
    gap = InverseGap(
        p99=float(np.percentile(error, 99)) if error.size else 0.0,
        max=float(error.max()) if error.size else 0.0,
    )
    report = FitReport(fold_fraction=fold_fraction, flags=tuple(flags), inverse_consistency_mm=gap)
    return DeformableRecord(
        placement, mm, total, inverse, footprint, report, method, inverse_source, facts
    )


def _residual_px(placement: Placement, mm_per_px: float, native_xy: np.ndarray) -> np.ndarray:
    """A full map *native_xy* (section grid pixel centres to native atlas-plane pixels) as the
    displacement over *placement*, section grid pixels."""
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
    """A full map *native_xy* as the displacement field over *frame*'s linear placement, mm."""
    return _residual_px(frame.placement, frame.spacing_mm, native_xy) * frame.spacing_mm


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
    """The record of a full map *native_xy* ``(H, W, 2)`` (each fixed image grid pixel's native
    atlas pixel), its inverse *inverse_xy* (each centre's grid point the map carries to where
    the placement puts it) or else a fixed-point inversion."""
    mm = float(frame.spacing_mm)
    forward_px = _residual_px(frame.placement, mm, native_xy)
    if inverse_xy is None:
        inverse_px = invert_px(forward_px, -forward_px)
        source = "fixed-point inversion of the supplied map"
    else:
        yy, xx = np.indices(forward_px.shape[:2], dtype=np.float64)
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
