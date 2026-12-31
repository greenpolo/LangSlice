"""One section's deformation as a record: its fields on the section grid, and the report a fit
writes about them.

A record is a folder holding ``fields.npz`` (the forward and inverse fields at float16 and the
footprint) and ``record.json`` (everything else, written last).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, JsonValue, ValidationError

from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.bands import in_bands, joined
from langslice.core.geometry.placement import Placement
from langslice.core.space import Plane
from langslice.core.stack.deformation import FitFlag, FoldsFlag, OutsizedFlag, RegionFlag
from langslice.core.stack.part import Part, Shape
from langslice.runtime.files import atomic_file, write_json_atomic


@dataclass(frozen=True)
class FlagLimits:
    """Where a fit's report raises a flag, for the adult mouse brain (areas and lengths scale
    with the atlas's brain size): a region placed over less than *min_region_area_mm2* raises
    none; FOLDS above *fold_fraction* of the footprint folded; DISPLACEMENT_OUTSIZED when the
    median displacement passes *outsized_median_mm*, or the largest passes
    *outsized_max_fraction* of the tissue's extent, never less than the median's limit (on a
    section under 6 mm across a tenth of it is below the median's limit, which an ordinary
    warp's largest displacement passes). Rough biological defaults, reported and never
    enforced."""

    min_region_area_mm2: float = 0.02
    fold_fraction: float = 0.001
    outsized_max_fraction: float = 0.1
    outsized_median_mm: float = 0.6


FLAG_LIMITS = FlagLimits()

RECORD_VERSION = 4
RECORD_FILE = "record.json"
FIELDS_FILE = "fields.npz"
FIELD_DTYPE = np.float16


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
    """How a map *xy* ``(H, W, 2)`` (each pixel's point anywhere, such as a
    deformation's native atlas pixels) folds: ``fold_fraction``, the share of
    pixels (of *mask*'s, when given) where the map turns over (its Jacobian
    determinant is 0 or less, the measure a deformation's record keeps), and
    ``min_area_ratio`` / ``max_area_ratio``, the least and most a pixel's
    area changes against the map's median pixel."""
    values = np.asarray(xy, dtype=np.float64)
    dx_dy, dx_dx = np.gradient(values[..., 0])
    dy_dy, dy_dx = np.gradient(values[..., 1])
    determinant = dx_dx * dy_dy - dx_dy * dy_dx
    held = determinant if mask is None else determinant[np.asarray(mask, dtype=bool)]
    if held.size == 0:
        return {"fold_fraction": 0.0, "min_area_ratio": 1.0, "max_area_ratio": 1.0}
    typical = float(np.median(np.abs(held))) or 1.0
    return {
        "fold_fraction": float(np.mean(held <= 0)),
        "min_area_ratio": float(held.min() / typical),
        "max_area_ratio": float(held.max() / typical),
    }


@dataclass(frozen=True)
class DisplacementReport:
    """The largest and median displacement over the tissue, the tissue's extent, and the limits
    DISPLACEMENT_OUTSIZED is raised past (millimetres)."""

    max_mm: float
    median_mm: float
    tissue_extent_mm: float
    max_limit_mm: float
    median_limit_mm: float
    measured: bool

    @property
    def outsized(self) -> bool:
        """Whether either value passes its limit."""
        return self.measured and (
            self.max_mm > self.max_limit_mm or self.median_mm > self.median_limit_mm
        )


def displacement_report(
    field_mm: np.ndarray, mm_per_px: float, footprint: np.ndarray, brain_scale: float = 1.0
) -> DisplacementReport:
    """Max and median displacement in *footprint* and their limits."""
    magnitude = displacement_in(field_mm, footprint)
    rows, cols = np.nonzero(footprint)
    extent_mm = 0.0
    if rows.size:
        extent_mm = float(max(rows.max() - rows.min(), cols.max() - cols.min()) + 1) * mm_per_px
    median_limit = FLAG_LIMITS.outsized_median_mm * brain_scale
    return DisplacementReport(
        max_mm=float(magnitude.max()) if magnitude.size else 0.0,
        median_mm=float(np.median(magnitude)) if magnitude.size else 0.0,
        tissue_extent_mm=extent_mm,
        max_limit_mm=max(FLAG_LIMITS.outsized_max_fraction * extent_mm, median_limit),
        median_limit_mm=median_limit,
        measured=bool(magnitude.size),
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
    pixels' Jacobian determinants sum to 0 or less: over the regions placed on at least
    *min_area_px* pixels and not *excluded* (marked damage)."""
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
        name = acronyms.get(uid, str(uid))
        if count[k] == 0:
            vanished.append(name)
        elif jac_sum[k] <= 0:
            folded.append(name)
    flags: list[FitFlag] = []
    if vanished:
        flags.append(RegionFlag(code="REGION_VANISHED", regions=tuple(vanished)))
    if folded:
        flags.append(RegionFlag(code="REGION_FOLDED", regions=tuple(folded)))
    return flags


class InverseGap(Part):
    """How far the inverse field misses undoing the forward one over the tissue, millimetres."""

    p99: float
    max: float


class FitReport(Part):
    """What a fit's record says of its fields: the share of the tissue that folds, the flags
    raised, and the inverse's consistency."""

    fold_fraction: float
    flags: tuple[FitFlag, ...] = ()
    inverse_consistency_mm: InverseGap


def diagnose(
    field_mm: np.ndarray,
    mm_per_px: float,
    footprint: np.ndarray,
    *,
    regions: list[FitFlag],
    brain_scale: float = 1.0,
    base_field_mm: np.ndarray | None = None,
) -> tuple[float, list[FitFlag]]:
    """``(fold fraction, flags)`` of a composed *field_mm* over *footprint*: the *regions*'
    flags, FOLDS, and DISPLACEMENT_OUTSIZED measured on what *field_mm* adds to
    *base_field_mm* (what the warp builds on; without it the linear placement). The millimetre
    limits are the adult mouse's times the atlas's *brain_scale*."""
    in_tissue = jacobian_determinant(field_mm, mm_per_px)[footprint]
    fold_fraction = float(np.mean(in_tissue <= 0)) if in_tissue.size else 0.0
    flags = list(regions)
    if fold_fraction > FLAG_LIMITS.fold_fraction:
        flags.append(FoldsFlag(fold_fraction=round(fold_fraction, 5)))
    added = field_mm if base_field_mm is None else field_mm - base_field_mm
    shift = displacement_report(added, mm_per_px, footprint, brain_scale)
    if shift.outsized:
        flags.append(
            OutsizedFlag(
                max_mm=round(shift.max_mm, 3),
                median_mm=round(shift.median_mm, 3),
                max_limit_mm=round(shift.max_limit_mm, 3),
                median_limit_mm=round(shift.median_limit_mm, 3),
            )
        )
    return fold_fraction, flags


class PlacementFacts(Part):
    """A record's linear placement as ``record.json`` holds it: the plane, the section grid's
    spacing and the native atlas plane to section grid matrix (``atlas_to_section``)."""

    position_mm: float
    plane: Plane
    pitch_deg: float
    yaw_deg: float
    atlas_to_section: tuple[tuple[float, float, float], ...]
    section_mm_per_px: float


def placement_json(placement: Placement, mm_per_px: float) -> dict[str, JsonValue]:
    """A record's placement as ``record.json`` holds it (:class:`PlacementFacts`)."""
    to_pixels = placement.plane_to_pixels(mm_per_px)
    return PlacementFacts(
        position_mm=float(placement.plane.position_mm),
        plane=placement.slicing_plane,
        pitch_deg=float(placement.plane.pitch_deg),
        yaw_deg=float(placement.plane.yaw_deg),
        atlas_to_section=tuple((float(a), float(b), float(c)) for a, b, c in to_pixels),
        section_mm_per_px=float(mm_per_px),
    ).to_json()


def placement_from_json(value: object) -> tuple[Placement, float]:
    """``(placement, section mm per pixel)`` of what :func:`placement_json` wrote;
    ``ValueError`` names a bad key."""
    facts = PlacementFacts.model_validate(value)
    plane = SlicePlane(facts.position_mm, facts.pitch_deg, facts.yaw_deg)
    to_pixels = np.asarray(facts.atlas_to_section, dtype=np.float64)
    mm = facts.section_mm_per_px
    return Placement.from_plane_to_pixels(facts.plane, plane, to_pixels, mm), mm


class RecordFile(Shape):
    """``record.json``: the record's placement, the method that made it, how its inverse was
    made, its report and what its maker recorded (*facts*)."""

    version: Literal[4] = RECORD_VERSION
    placement: PlacementFacts
    method: str
    inverse_source: str
    report: FitReport
    facts: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


@dataclass
class DeformableRecord:
    """One section's linear placement plus its deformation over it, on its section grid.

    ``field_mm`` carries a section pixel to the placed atlas and ``inverse_field_mm`` back,
    ``(rows, cols, 2)`` ``(dx, dy)`` millimetres at storage precision; ``footprint`` is the
    tissue the warp places. A record is the whole deformation: composed onto every step
    before it.
    """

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

    def save(self, directory: str | Path) -> Path:
        """Write the record in *directory*: its fields, then ``record.json`` last."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / RECORD_FILE).unlink(missing_ok=True)
        with atomic_file(out / FIELDS_FILE) as handle:
            np.savez_compressed(
                handle,
                field=self.field_mm.astype(FIELD_DTYPE),
                inverse=self.inverse_field_mm.astype(FIELD_DTYPE),
                footprint=self.footprint.astype(bool),
            )
        facts = RecordFile(
            placement=PlacementFacts.model_validate(placement_json(self.placement, self.mm_per_px)),
            method=self.method,
            inverse_source=self.inverse_source,
            report=self.report,
            facts=self.facts,
        )
        write_json_atomic(out / RECORD_FILE, facts.to_json())
        return out

    @classmethod
    def load(cls, directory: str | Path) -> DeformableRecord:
        """The record in *directory*; ``ValueError`` for an unreadable one."""
        root = Path(directory)
        try:
            held = RecordFile.model_validate(read_record_json(root))
            with np.load(root / FIELDS_FILE, allow_pickle=False) as arrays:
                forward = np.asarray(arrays["field"], dtype=np.float32)
                inverse = np.asarray(arrays["inverse"], dtype=np.float32)
                footprint = np.asarray(arrays["footprint"], dtype=bool)
        except (OSError, KeyError, ValidationError) as exc:
            raise ValueError(f"{root / RECORD_FILE}: {exc}") from exc
        placement, mm_per_px = placement_from_json(held.placement.to_json())
        return cls(
            placement=placement,
            mm_per_px=mm_per_px,
            field_mm=forward,
            inverse_field_mm=inverse,
            footprint=footprint,
            report=held.report,
            method=held.method,
            inverse_source=held.inverse_source,
            facts=held.facts,
        )


def read_record_json(directory: Path) -> dict[str, JsonValue]:
    """A record folder's ``record.json`` as JSON; ``ValueError`` when it holds no object."""
    try:
        data = json.loads((directory / RECORD_FILE).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"{directory / RECORD_FILE}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{directory / RECORD_FILE} holds no record")
    return data
