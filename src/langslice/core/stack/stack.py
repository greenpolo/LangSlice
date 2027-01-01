"""The stack: what the state files hold and every write changes; corrections are data
(``flip``, ``rotation_deg``, ``index_corrected``) and the image files are never modified."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable, Sequence

from pydantic import Field

from langslice.core.refusal import RefusedError
from langslice.core.space import Plane
from langslice.core.stack.part import Flag, Shape, Whole
from langslice.core.stack.section import FLAT, Angles, MixedAnglesError, SectionRecord

NAMES_LISTED = 8


def plane_angles(state: Stack, angles: Angles | None) -> Angles:
    """*angles* as floats, or, when None, the stack's one angle (refused when sections differ)."""
    return state.stack_angles if angles is None else (float(angles[0]), float(angles[1]))


def initial_positions(
    count: int, bounds: tuple[float, float], start_mm: float | None, spacing_mm: float | None
) -> list[float]:
    """ABBA's initial positions: from *start_mm* (default: the run centred in *bounds*) every
    *spacing_mm* (default: spread over *bounds*), clamped to *bounds*."""
    low, high = float(bounds[0]), float(bounds[1])
    spacing = float(spacing_mm) if spacing_mm else (high - low) / max(count, 1)
    start = (low + high - (count - 1) * spacing) / 2.0 if start_mm is None else float(start_mm)
    return [min(max(start + index * spacing, low), high) for index in range(count)]


def filename_stem(name: str) -> str:
    """*name* without its extension (``s01.tif`` -> ``s01``)."""
    base, dot, _extension = name.rpartition(".")
    return base if dot and base else name


class Stack(Shape):
    """The whole stack: the atlas and plane a position is on, its sections (in discovered
    order), the gaps the agent concluded are real (*interval_breaks*, corrected indices), the
    job's notes and whether it was submitted."""

    atlas: str = ""
    plane: Plane = "coronal"
    interval_breaks: list[Whole] = Field(default_factory=list[int])
    notes: list[str] = Field(default_factory=list[str])
    slices: list[SectionRecord] = Field(default_factory=list[SectionRecord])
    submitted: Flag = False

    def in_order(self) -> list[SectionRecord]:
        """The sections sorted by their corrected order."""
        return sorted(self.slices, key=lambda section: section.index_corrected)

    def by_id(self, section_id: str) -> SectionRecord | None:
        """The section with filename *section_id*, or None."""
        return next((s for s in self.slices if s.id == section_id), None)

    def resolve(self, ref: object) -> SectionRecord | None:
        """The section *ref* names: its filename, or the one section whose stem, short name
        (:meth:`short_names`) or filename start it is; else None. Numbers name none."""
        text = str(ref).strip()
        shorts = self.short_names()
        tests: tuple[Callable[[SectionRecord], bool], ...] = (
            lambda s: s.id == text,
            lambda s: filename_stem(s.id) == text,
            lambda s: shorts[s.id] == text,
            lambda s: bool(text) and s.id.startswith(text),
        )
        for matches in tests:
            hits = [section for section in self.slices if matches(section)]
            if len(hits) == 1:
                return hits[0]
        return None

    def short_names(self) -> dict[str, str]:
        """Each section's short name: its stem less the start every stem shares, cut back to a
        separator (``hbp-00173_..__s28.png`` -> ``s28``); the stems when those clash or are
        empty."""
        stems = {s.id: filename_stem(s.id) for s in self.slices}
        if len(stems) < 2:
            return stems
        low, high = min(stems.values()), max(stems.values())
        same = [a == b for a, b in zip(low, high, strict=False)]
        shared = low[: same.index(False) if False in same else len(same)]
        cut = max(shared.rfind(mark) for mark in "_-. ") + 1
        shorts = {sid: stem[cut:] for sid, stem in stems.items()}
        if not all(shorts.values()) or len(set(shorts.values())) < len(shorts):
            return stems
        return shorts

    @property
    def mixed_angles(self) -> bool:
        """Whether the sections' cutting angles differ."""
        return len({section.angles for section in self.slices}) > 1

    @property
    def stack_angles(self) -> Angles:
        """The ``(pitch, yaw)`` every section shares (flat when empty);
        :class:`MixedAnglesError` when they differ."""
        planes = {section.angles for section in self.slices}
        if len(planes) > 1:
            raise MixedAnglesError(
                "The sections of this stack have different cutting angles; "
                "read each section's own (SectionRecord.angles)."
            )
        return next(iter(planes), FLAT)

    @property
    def view_angles(self) -> Angles:
        """The plane an atlas picture without a section is drawn at: the stack's one angle, or
        the sections' median pitch and yaw."""
        if not self.mixed_angles:
            return self.stack_angles
        return (
            float(statistics.median(s.pitch_deg for s in self.slices)),
            float(statistics.median(s.yaw_deg for s in self.slices)),
        )

    def drawn_at_median(self, angles: Angles) -> bool:
        """Whether a picture at *angles* is drawn at the differing sections' median plane."""
        return self.mixed_angles and (float(angles[0]), float(angles[1])) == self.view_angles

    def set_angles(self, angles: Angles) -> None:
        """Set every section's cutting angles to ``(pitch, yaw)`` degrees."""
        for section in self.slices:
            section.angles = (float(angles[0]), float(angles[1]))


def normalize_to_atlas_order(state: Stack) -> bool:
    """Make the corrected order run with increasing position, mirroring it (and the interval
    breaks) when it runs the other way; whether it was reversed."""
    ordered = state.in_order()
    n = len(ordered)
    if n < 2 or ordered[-1].position_mm >= ordered[0].position_mm:
        return False
    for section in ordered:
        section.index_corrected = n - 1 - section.index_corrected
    state.interval_breaks = sorted(n - i for i in state.interval_breaks if 0 < i < n)
    return True


def break_ids(state: Stack) -> list[str]:
    """The interval breaks as the filenames after each gap."""
    by_index = {section.index_corrected: section.id for section in state.slices}
    return [by_index[index] for index in state.interval_breaks if index in by_index]


def unknown_sections(state: Stack, refs: Sequence[object]) -> RefusedError:
    """The refusal for *refs* that name no section, listing the first :data:`NAMES_LISTED`
    filenames."""
    unknown = [str(ref) for ref in refs]
    names = sorted(section.id for section in state.slices)
    listed = names[:NAMES_LISTED]
    shared = [ref for ref in unknown if sum(filename_stem(n) == ref.strip() for n in names) > 1]
    words = [
        (
            f"No section is named {', '.join(repr(ref) for ref in unknown)}. Sections are named "
            "by filename (or the filename without its extension, when no other section shares it)."
        )
    ]
    if any(ref.strip().lstrip("-").isdigit() for ref in unknown):
        words.append("Sections have no numbers to name them by.")
    if shared:
        words.append(
            f"{', '.join(repr(ref) for ref in shared)}: more than one file has this name "
            "without its extension; give the whole filename."
        )
    more = len(names) - len(listed)
    tail = f" and {more} more (status lists every id)." if more > 0 else "."
    words.append(f"Section ids (status, look and submit use these): {', '.join(listed)}{tail}")
    return RefusedError(" ".join(words), unknown=unknown, filenames=listed)


def named_section(state: Stack, ref: object) -> SectionRecord:
    """The section *ref* names, else refused (:func:`unknown_sections`)."""
    return named_sections(state, [ref])[0]


def named_sections(
    state: Stack, refs: Iterable[object], *, unique: bool = True
) -> list[SectionRecord]:
    """The sections *refs* name, in order; refused naming every unknown ref."""
    found: list[SectionRecord] = []
    unknown: list[str] = []
    for ref in refs:
        record = state.resolve(ref)
        if record is None:
            unknown.append(str(ref))
        elif not unique or all(held.id != record.id for held in found):
            found.append(record)
    if unknown:
        raise unknown_sections(state, unknown)
    return found
