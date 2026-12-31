"""A section's applied deformation as the stack refers to it, and the numbers a fit reports."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from langslice.core.stack.part import Part

FitStart = Literal["linear", "current"]
"""What a deformation step is built on: the linear placement, or the section's deformation."""
FIT_STARTS: tuple[FitStart, ...] = ("linear", "current")


def _empty(value: object) -> bool:
    return not value


class Step(Part):
    """One step of a deformation: the *method* that made it, its *start*, its *settings* by the
    tools' names and the maker's *note*."""

    method: str
    start: FitStart = "linear"
    settings: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue], exclude_if=_empty)
    note: str = Field(default="", exclude_if=_empty)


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
"""One flag a fit raised: not a refusal, the fit is written and its row says ``flagged``."""


class FitSummary(Part):
    """A deformation's numbers: its displacement over the tissue it places (and, with
    ``step_displacement_mm``, what its last step changed), its fold fraction and its flags."""

    displacement_mm: Spread
    step_displacement_mm: Spread | None = Field(default=None, exclude_if=_empty)
    fold_fraction: float
    flags: tuple[FitFlag, ...] = Field(default=(), exclude_if=_empty)


SHOWN_REGIONS = 3
"""Regions :func:`flag_words` names per flag; the rest are counted."""


def flag_words(summary: FitSummary) -> str:
    """A deformation's flags in one short line, empty when it raised none:
    ``FOLDS 0.4%; DISPLACEMENT_OUTSIZED max 1.20 mm; REGION_VANISHED CA1, DG``."""
    words: list[str] = []
    for flag in summary.flags:
        match flag:
            case FoldsFlag():
                words.append(f"{flag.code} {flag.fold_fraction:.1%}")
            case OutsizedFlag():
                words.append(f"{flag.code} max {flag.max_mm:.2f} mm")
            case RegionFlag():
                shown = ", ".join(flag.regions[:SHOWN_REGIONS])
                more = len(flag.regions) - SHOWN_REGIONS
                tail = f" and {more} more" if more > 0 else ""
                words.append(f"{flag.code} {shown}{tail}" if shown else flag.code)
    return "; ".join(words)


class Folds(Part):
    """A landmark warp's folded triangles: the share of the section grid they cover and each
    one's pair ids."""

    area_fraction: float
    triangles: tuple[tuple[str, ...], ...]


class LandmarkWarp(Part):
    """What a landmark warp was built from: its pairs' *revision*, and its *folds* (None when
    it has none). The deformation it was composed on is the reference's second record."""

    revision: str
    folds: Folds | None = Field(default=None, exclude_if=_empty)


class DeformationRef(Part):
    """A section's reference to the deformation it holds.

    *key* is the saved record's key (its folder is ``deformable/<key[:24]>``) and *linear_key*
    that of the linear placement it was fitted on. *records* are the record folders it is made
    of, its own first, then the records it was composed on. *steps* made it, first first.
    *summary* holds its numbers; *landmark* what a landmark warp was built from (None for every
    other fit).
    """

    key: str
    linear_key: str
    steps: tuple[Step, ...]
    records: tuple[str, ...] = ()
    summary: FitSummary | None = None
    inverse_source: str = ""
    landmark: LandmarkWarp | None = Field(default=None, exclude_if=_empty)
