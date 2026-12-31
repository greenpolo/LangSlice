"""A section's deformation as the job keeps it: saved records and their summary.

What every deformable fit and the job share, whichever engine made the field: the image a fit
reads on the fixed image grid, a store of records cached in memory and saved under the
section's folder, and the linear key that drops a deformation when its placement changes.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from langslice.core.geometry.linear_placement import digest
from langslice.core.refusal import RefusedError
from langslice.core.sections import images
from langslice.core.stack import legacy
from langslice.core.stack.affine import placement_fields
from langslice.core.stack.deformable_record import (
    RECORD_FILE,
    RECORD_VERSION,
    DeformableRecord,
    displacement_in,
    read_record_json,
)
from langslice.core.stack.deformation import DeformationRef, FitSummary, Spread, Step
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.runtime.machine import memory_scaled

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace

FIT_LONG_EDGE = 1536
"""The long edge, in pixels, of the render a section image is read from for a fit."""
CACHE_BASE = 8
"""Records a store keeps in memory per step of the machine's memory (:func:`memory_scaled`)."""
PUT_BACK = (
    "Write the section a new deformation built on its linear placement (start='linear'), "
    "or write it a new placement, which clears the deformation."
)
"""How to leave a deformation that cannot be read: write another one, or a new placement."""


def linear_key(state: Stack, section: SectionRecord) -> str:
    """Identity of the section's linear placement, which a warp is fitted on."""
    return digest(
        {
            "atlas": state.atlas,
            "plane": state.plane,
            "position_mm": section.position_mm,
            "angles": [section.pitch_deg, section.yaw_deg],
            "flip": section.flip,
            "rotation_deg": section.rotation_deg,
            "transform": placement_fields(section.transform),
        }
    )


def clear_stale(state: Stack) -> list[str]:
    """Drop every deformation whose linear placement changed; return those ids."""
    cleared: list[str] = []
    for section in state.in_order():
        held = section.deformation
        if held and held.linear_key != linear_key(state, section):
            section.deformation = None
            cleared.append(section.id)
    return cleared


def section_image(
    ctx: Workspace, record: SectionRecord, name: str, size: tuple[int, int]
) -> Image.Image:
    """Section image *name* on the fixed image grid of *size*; ``ValueError`` for a name the
    section lacks."""
    from langslice.core.sections.renders import render_slice

    if images.kind_of(ctx, record, name) is None:
        raise ValueError(
            f"{record.id} has no section image {name!r}; its images: "
            f"{', '.join(images.image_names(ctx, record))}"
        )
    image = render_slice(ctx, record, long_edge=FIT_LONG_EDGE, look=images.OneImage(name))
    wanted = (int(size[0]), int(size[1]))
    if image.size != wanted:
        image = image.resize(wanted, Image.Resampling.BILINEAR)
    return image


def folder_name(key: str) -> str:
    """The folder a record of *key* is saved in: the key's first 24 hex digits."""
    return key[:24]


def read_record(folder: Path) -> DeformableRecord:
    """The record saved in *folder*, of this format or 0.3's; ``ValueError`` when unreadable."""
    meta = read_record_json(folder)
    version = meta.get("version")
    if version == RECORD_VERSION:
        return DeformableRecord.load(folder)
    if version == legacy.OLD_RECORD_VERSION:
        return legacy.old_record(folder)
    raise ValueError(
        f"{folder / RECORD_FILE}: record format {version!r}, which this LangSlice does not "
        f"read (it reads {RECORD_VERSION} and {legacy.OLD_RECORD_VERSION})"
    )


class RecordStore:
    """Fitted records by key: the most recent in memory, all of them on disk in
    ``<folder_of(section)>/<key[:24]>``. The store removes no saved record (the job deletes
    one a write replaced)."""

    def __init__(self, folder_of: Callable[[str], Path]) -> None:
        self.folder_of = folder_of
        self.cache: OrderedDict[str, DeformableRecord] = OrderedDict()
        self._lock = threading.Lock()

    def directory(self, section_id: str, key: str) -> Path:
        """The folder the record of *key* for *section_id* is saved in."""
        return Path(self.folder_of(section_id)) / folder_name(key)

    def get(self, section_id: str, key: str) -> DeformableRecord | None:
        """Return the record saved under *key* for *section_id*, None when none is saved.

        Refused when one is saved that cannot be read (a format this version does not read,
        its files gone).
        """
        with self._lock:
            record = self.cache.get(key)
        if record is None:
            folder = self.directory(section_id, key)
            if not (folder / RECORD_FILE).exists():
                return None
            try:
                record = read_record(folder)
            except ValueError as exc:
                raise RefusedError(
                    f"{section_id}'s deformation cannot be read ({exc}); nothing was drawn or "
                    "fitted from it. Write the section a new deformation, or a new placement, "
                    "which clears it.",
                    id=section_id,
                ) from exc
        self.put(key, record)
        return record

    def put(self, key: str, record: DeformableRecord) -> None:
        """Keep *record* in memory under *key*."""
        with self._lock:
            self.cache[key] = record
            self.cache.move_to_end(key)
            while len(self.cache) > memory_scaled(CACHE_BASE):
                self.cache.popitem(last=False)

    def save(self, section_id: str, key: str, record: DeformableRecord) -> Path:
        """Save *record* under *key*, once; the folder it is in."""
        folder = self.directory(section_id, key)
        if not (folder / RECORD_FILE).exists():
            record.save(folder)
        return folder

    def current(self, state: Stack, section: SectionRecord) -> DeformableRecord | None:
        """The section's applied record, when it still sits on its placement (:func:`applied`)
        and is saved; refused for one saved that cannot be read."""
        held = applied(state, section)
        return None if held is None else self.get(section.id, held.key)

    def applied_record(self, state: Stack, section: SectionRecord) -> DeformableRecord | None:
        """:meth:`current`, but refused when the section names a record that is not saved
        either: what an export or a point carried through the registration must not skip."""
        record = self.current(state, section)
        if record is None and applied(state, section) is not None:
            raise RefusedError(
                f"{section.id}: its applied deformation record cannot be read", id=section.id
            )
        return record


def applied(state: Stack, section: SectionRecord) -> DeformationRef | None:
    """The section's deformation while it still sits on the placement it was fitted on."""
    held = section.deformation
    if held is None or held.linear_key != linear_key(state, section):
        return None
    return held


def _spread(field_mm: np.ndarray, footprint: np.ndarray) -> Spread:
    magnitude = displacement_in(field_mm, footprint)
    if not magnitude.size:
        return Spread(max=0.0, median=0.0)
    return Spread(
        max=round(float(magnitude.max()), 3), median=round(float(np.median(magnitude)), 3)
    )


def summary(record: DeformableRecord, previous: DeformableRecord | None) -> FitSummary:
    """A deformation's numbers: its displacement over its footprint (and, with *previous*, the
    change from it), its fold fraction and its flags."""
    step = None
    if previous is not None and previous.field_mm.shape == record.field_mm.shape:
        step = _spread(record.field_mm - previous.field_mm, record.footprint)
    return FitSummary(
        displacement_mm=_spread(record.field_mm, record.footprint),
        step_displacement_mm=step,
        fold_fraction=round(record.report.fold_fraction, 5),
        flags=record.report.flags,
    )


def reference(
    key: str,
    linear: str,
    record: DeformableRecord,
    step: Step,
    numbers: FitSummary,
    previous: DeformationRef | None = None,
) -> DeformationRef:
    """What ``SectionRecord.deformation`` holds for an applied record. A *step* that builds on
    *previous* (its ``start`` is ``current``) keeps that one's steps and records before its
    own."""
    built_on = previous if previous is not None and step.start == "current" else None
    return DeformationRef(
        key=key,
        linear_key=linear,
        steps=(step,) if built_on is None else (*built_on.steps, step),
        records=(folder_name(key),) if built_on is None else (folder_name(key), *built_on.records),
        summary=numbers,
        inverse_source=record.inverse_source,
    )
