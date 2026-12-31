"""A section's applied deformation as the stack refers to it, and the numbers a fit reports."""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import Field, JsonValue

from langslice.core.stack.part import Part

FitStart = Literal["linear", "current"]
"""What a step is built on: the linear placement, or the section's deformation."""
SHOWN_REGIONS = 3


class Step(Part):
    """One step of a deformation: its *method*, *start*, *settings* (by the tools' names) and
    the maker's *note*."""

    method: str
    start: FitStart = "linear"
    settings: dict[str, JsonValue] = Field(
        default_factory=dict[str, JsonValue], exclude_if=operator.not_
    )
    note: str = Field(default="", exclude_if=operator.not_)


class Spread(Part):
    """The largest and the median of a displacement over the tissue, millimetres."""

    max: float
    median: float


class FoldsFlag(Part):
    """More of the tissue folded (Jacobian determinant 0 or less) than the limit allows."""

    code: Literal["FOLDS"] = "FOLDS"
    fold_fraction: float


class OutsizedFlag(Part):
    """The displacement's largest or median value passed its limit (millimetres)."""

    code: Literal["DISPLACEMENT_OUTSIZED"] = "DISPLACEMENT_OUTSIZED"
    max_mm: float
    median_mm: float
    max_limit_mm: float
    median_limit_mm: float


class RegionFlag(Part):
    """Atlas regions the warp makes vanish from the section, or fold over themselves."""

    code: Literal["REGION_VANISHED", "REGION_FOLDED"]
    regions: tuple[str, ...] = ()


FitFlag = Annotated[FoldsFlag | OutsizedFlag | RegionFlag, Field(discriminator="code")]
"""A flag a fit raised: not a refusal; the fit is written and its row says ``flagged``."""


class FitSummary(Part):
    """A deformation's displacement over its tissue (and ``step_displacement_mm``, its last
    step's change), its fold fraction and its flags."""

    displacement_mm: Spread
    step_displacement_mm: Spread | None = Field(default=None, exclude_if=operator.not_)
    fold_fraction: float
    flags: tuple[FitFlag, ...] = Field(default=(), exclude_if=operator.not_)


def flag_words(summary: FitSummary) -> str:
    """The flags in one line, empty for none:
    ``FOLDS 0.4%; DISPLACEMENT_OUTSIZED max 1.20 mm; REGION_VANISHED CA1, DG``."""
    words: list[str] = []
    for flag in summary.flags:
        match flag:
            case FoldsFlag():
                words.append(f"{flag.code} {flag.fold_fraction:.1%}")
            case OutsizedFlag():
                words.append(f"{flag.code} max {flag.max_mm:.2f} mm")
            case RegionFlag():
                more = len(flag.regions) - SHOWN_REGIONS
                tail = f" and {more} more" if more > 0 else ""
                shown = ", ".join(flag.regions[:SHOWN_REGIONS])
                words.append(f"{flag.code} {shown}{tail}" if shown else flag.code)
    return "; ".join(words)


class Folds(Part):
    """A landmark warp's folded triangles: their share of the grid and each one's pair ids."""

    area_fraction: float
    triangles: tuple[tuple[str, ...], ...]


class LandmarkWarp(Part):
    """What a landmark warp was built from: its pairs' *revision* and its *folds*."""

    revision: str
    folds: Folds | None = Field(default=None, exclude_if=operator.not_)


class DeformationRef(Part):
    """A section's reference to its deformation: the record's *key*, the *linear_key* of the
    placement it was fitted on, the record folders it is made of (*records*, its own first),
    the *steps* that made it, its *summary*, and *landmark* for a landmark warp."""

    key: str
    linear_key: str
    steps: tuple[Step, ...]
    records: tuple[str, ...] = ()
    summary: FitSummary | None = None
    inverse_source: str = ""
    landmark: LandmarkWarp | None = Field(default=None, exclude_if=operator.not_)
