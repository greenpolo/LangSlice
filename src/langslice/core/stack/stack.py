"""The stack state: what the state files hold, the result, and what every tool writes.

One object, one JSON shape, three uses. Corrections are data: ``flip``,
``rotation_deg`` and ``index_corrected`` describe a view over the discovered
stack, and the user's image files are never modified.
"""

from __future__ import annotations

import os
import statistics
from collections.abc import Iterable

from pydantic import ConfigDict, Field

from langslice.core.refusal import RefusedError
from langslice.core.space import Plane
from langslice.core.stack.part import Flag, Shape, Whole
from langslice.core.stack.section import (
    FLAT,
    Angles,
    MixedAngles,
    SectionRecord,
)


def plane_angles(state: Stack, angles: Angles | None) -> Angles:
    """*angles* as floats, or, when None, the stack's one angle (refused when sections differ)."""
    return state.stack_angles if angles is None else (float(angles[0]), float(angles[1]))


def initial_positions(
    count: int,
    bounds: tuple[float, float],
    start_mm: float | None,
    spacing_mm: float | None,
) -> list[float]:
    """Return the initial position of each of *count* sections, the first section's first.

    ABBA's rule: the first section at *start_mm*, each next one *spacing_mm*
    further along the cutting axis, every position clamped to the atlas volume
    (*bounds*, its extent in millimetres). Without a spacing the stack spreads
    over the whole volume; without a start the run is centred in it.
    """
    low, high = float(bounds[0]), float(bounds[1])
    spacing = (high - low) / max(count, 1)
    if spacing_mm:
        spacing = float(spacing_mm)
    start = (low + high - (count - 1) * spacing) / 2.0
    if start_mm is not None:
        start = float(start_mm)
    return [min(max(start + index * spacing, low), high) for index in range(count)]


class Stack(Shape):
    """Hold the whole stack: what a position means, its sections and run bookkeeping.

    The job publishes one stack and never changes it in place: its write block works on a
    copy and publishes that, so a reader that took the stack once reads one consistent state.

    Parameters
    ----------
    atlas
        The BrainGlobe atlas name.
    plane
        The cutting plane: ``coronal``, ``sagittal`` or ``horizontal``.
    interval_breaks
        Corrected indices of the sections after a gap the agent concluded is
        real.
    notes
        What the job noted of its own making (its ingest, the host's inputs).
    slices
        The sections, in discovered order.
    submitted
        Whether the agent submitted the stack.
    """

    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="constants")

    atlas: str = ""
    plane: Plane = "coronal"
    interval_breaks: list[Whole] = Field(default_factory=list[int])
    notes: list[str] = Field(default_factory=list[str])
    slices: list[SectionRecord] = Field(default_factory=list[SectionRecord])
    submitted: Flag = False

    def in_order(self) -> list[SectionRecord]:
        """Return the sections sorted by their corrected order."""
        return sorted(self.slices, key=lambda section: section.index_corrected)

    def by_id(self, section_id: str) -> SectionRecord | None:
        """Return the section with filename *section_id*, or None."""
        return next((s for s in self.slices if s.id == section_id), None)

    def resolve(self, ref: object) -> SectionRecord | None:
        """Return the section a reference names, or None.

        Sections are named by filename only, never by a number. *ref* is a
        filename, a filename without its extension when exactly one section has
        that stem, a section's short name (:meth:`short_names`), or the start of
        exactly one filename (``M16_B_09`` for ``M16_B_09_Overlay.png``).
        """
        text = str(ref).strip()
        hit = self.by_id(text)
        if hit is not None:
            return hit
        stems = [s for s in self.slices if filename_stem(s.id) == text]
        if len(stems) == 1:
            return stems[0]
        shorts = [s for s, name in self.short_names().items() if name == text]
        if len(shorts) == 1:
            return self.by_id(shorts[0])
        begun = [s for s in self.slices if text and s.id.startswith(text)]
        if len(begun) == 1:
            return begun[0]
        return None

    def short_names(self) -> dict[str, str]:
        """Return each section's filename and the short name a reference may use.

        The short name is the filename without its extension and without the
        part every filename in the stack shares at its start, cut back to the
        last separator (``_``, ``-``, ``.`` or a space) in that part:
        ``hbp-00173_262_902_1322__s28.png`` in a stack of ``..__sNN`` files is
        ``s28``. A stack whose short names would be empty or clash keeps the
        stems.
        """
        stems = {s.id: filename_stem(s.id) for s in self.slices}
        if len(stems) < 2:
            return stems
        shared = os.path.commonprefix(list(stems.values()))
        cut = max(shared.rfind(mark) for mark in "_-. ") + 1
        shorts = {sid: stem[cut:] for sid, stem in stems.items()}
        if not all(shorts.values()) or len(set(shorts.values())) < len(shorts):
            return stems
        return shorts

    @property
    def mixed_angles(self) -> bool:
        """Return whether the sections' cutting angles differ."""
        return len({section.angles for section in self.slices}) > 1

    @property
    def stack_angles(self) -> Angles:
        """Return the one ``(pitch, yaw)`` every section shares (flat for an empty stack).

        Raises :class:`MixedAngles` when the sections differ, so a reader that
        should use each section's own angles cannot take one silently.
        """
        planes = {section.angles for section in self.slices}
        if len(planes) > 1:
            raise MixedAngles(
                "The sections of this stack have different cutting angles; "
                "read each section's own (SectionRecord.angles)."
            )
        return next(iter(planes), FLAT)

    @property
    def view_angles(self) -> Angles:
        """Return the plane an atlas picture without a section is drawn at.

        The stack's one angle, or, when the sections differ, their median pitch
        and median yaw.
        """
        if not self.mixed_angles:
            return self.stack_angles
        pitches = [section.pitch_deg for section in self.slices]
        yaws = [section.yaw_deg for section in self.slices]
        return float(statistics.median(pitches)), float(statistics.median(yaws))

    def drawn_at_median(self, angles: Angles) -> bool:
        """Return whether a picture at *angles* is drawn at the differing sections' median plane.

        Such an atlas picture must say so in its caption.
        """
        plane = (float(angles[0]), float(angles[1]))
        return self.mixed_angles and plane == self.view_angles

    def set_angles(self, angles: Angles) -> None:
        """Set every section's cutting angles to *angles*, ``(pitch, yaw)`` in degrees."""
        pitch, yaw = float(angles[0]), float(angles[1])
        for section in self.slices:
            section.angles = (pitch, yaw)


def normalize_to_atlas_order(state: Stack) -> bool:
    """Make the corrected order run the atlas way (positions increasing); True when reversed.

    Called at submit. When the placed positions decrease along the corrected
    order, every ``index_corrected`` is mirrored (``n - 1 - i``) and each
    interval break is mapped to the section after that same gap in the new
    order (``n - i``).
    """
    ordered = state.in_order()
    if len(ordered) < 2:
        return False
    if ordered[-1].position_mm >= ordered[0].position_mm:
        return False
    n = len(ordered)
    for section in ordered:
        section.index_corrected = n - 1 - section.index_corrected
    state.interval_breaks = sorted(n - i for i in state.interval_breaks if 0 < i < n)
    return True


NAMES_LISTED = 8


def filename_stem(name: str) -> str:
    """*name* without its extension (``s01.tif`` -> ``s01``)."""
    base, dot, _extension = name.rpartition(".")
    return base if dot and base else name


def break_ids(state: Stack) -> list[str]:
    """The interval breaks (stored as corrected indices) as the filenames after each gap."""
    by_index = {section.index_corrected: section.id for section in state.slices}
    return [by_index[index] for index in state.interval_breaks if index in by_index]


def unknown_sections(state: Stack, refs: object) -> RefusedError:
    """The refusal for *refs* that name no section: its ``unknown`` refs as text, the first
    :data:`NAMES_LISTED` valid ``filenames``, and a message that says sections are named by
    filename (a number names none; a stem two files share needs the whole filename)."""
    unknown = [str(ref) for ref in (refs if isinstance(refs, (list, tuple)) else [refs])]
    names = sorted(section.id for section in state.slices)
    listed = names[:NAMES_LISTED]
    numbers = [ref for ref in unknown if ref.strip().lstrip("-").isdigit()]
    shared = [
        ref for ref in unknown if sum(filename_stem(name) == ref.strip() for name in names) > 1
    ]
    words = [
        f"No section is named {', '.join(repr(ref) for ref in unknown)}. Sections are "
        "named by filename (or the filename without its extension, when no other "
        "section shares it)."
    ]
    if numbers:
        words.append("Sections have no numbers to name them by.")
    if shared:
        words.append(
            f"{', '.join(repr(ref) for ref in shared)}: more than one file has "
            "this name without its extension; give the whole filename."
        )
    more = len(names) - len(listed)
    words.append(
        "Section ids (status, look and submit use these): "
        + ", ".join(listed)
        + (f" and {more} more (status lists every id)." if more > 0 else ".")
    )
    return RefusedError(" ".join(words), unknown=unknown, filenames=listed)


def named_section(state: Stack, ref: object) -> SectionRecord:
    """The section *ref* names, else refused (:func:`unknown_sections`)."""
    record = state.resolve(ref)
    if record is None:
        raise unknown_sections(state, [str(ref)])
    return record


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
