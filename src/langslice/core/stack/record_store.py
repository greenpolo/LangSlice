"""A section's deformation as the job keeps it: saved records and their summary.

What every deformable fit and the job share, whichever engine made the field:
the image a fit reads on the fixed image grid, a store of records cached in memory and
saved under the section's folder, and the linear key that drops a deformation
when its placement changes.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image

from langslice.core.geometry.linear_placement import digest
from langslice.core.jsonable import JsonObject
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections import images
from langslice.core.stack.affine import affine_fields
from langslice.core.stack.deformable_record import DeformableRecord, displacement_in
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.flags import SECTION_FLAGS, FitFlag
from langslice.core.stack.record_build import record_from_native_map
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.runtime.machine import memory_scaled

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame

FIT_LONG_EDGE = 1536
"""The long edge, in pixels, of the render a section image is read from for a fit."""
CACHE_BASE = 8
"""Records a store keeps in memory per step of the machine's memory (:func:`memory_scaled`)."""
MAX_FLAGS = 12
"""Flags a :func:`summary` lists; the rest are counted in ``more_flags``."""
_STORE_LOCK = threading.Lock()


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
            "transform": affine_fields(section.transform, ("params", "calibration")),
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


class FitStart(StrEnum):
    """Name what a deformation is built on (a step's ``start``)."""

    LINEAR = "linear"
    CURRENT = "current"


def section_image(
    ctx: Workspace,
    record: SectionRecord,
    name: str,
    size: tuple[int, int],
) -> tuple[Image.Image, Any]:
    """``(image, identity)`` of section image *name* on the fixed image grid of *size*.

    *identity* is ``{name, kind, digest}``, naming it for the record cache so a
    fit is not reused after the image is made again. ``ValueError`` for a name
    the section lacks.
    """
    from langslice.core.sections.renders import render_slice

    if images.kind_of(ctx, record, name) is None:
        raise ValueError(
            f"{record.id} has no section image {name!r}; its images: "
            f"{', '.join(images.image_names(ctx, record))}"
        )
    image = render_slice(ctx, record, long_edge=FIT_LONG_EDGE, look={"image": name})
    wanted = (int(size[0]), int(size[1]))
    if image.size != wanted:
        image = image.resize(wanted, Image.Resampling.BILINEAR)
    return image, images.identity(ctx, record, name)


def folder_name(key: str) -> str:
    """The folder a record of *key* is saved in: the key's first 24 hex digits."""
    return key[:24]


@dataclass
class RecordStore:
    """Fitted records by input key (memory, most recent first) and on disk.

    On disk a record is ``<folder>/<key[:24]>``: *folder_of* gives a section's
    folder; without it, ``<root>/<section filename>``. A record's parent is a
    sibling folder named in its ``record.json``. Nothing removes a saved
    record: undo returns to a parent's key. A record put here is rounded to
    the precision it is saved at, so memory and disk agree.
    """

    root: Path
    cache: OrderedDict[str, DeformableRecord] = field(default_factory=OrderedDict)
    folder_of: Callable[[str], Path] | None = None

    def directory(self, section_id: str, key: str) -> Path:
        """The folder the record of *key* for *section_id* is saved in."""
        if self.folder_of is not None:
            return Path(self.folder_of(section_id)) / folder_name(key)
        name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(section_id).name)
        return self.root / name / folder_name(key)

    def get(self, section_id: str, key: str) -> DeformableRecord | None:
        """Return the record saved under *key* for *section_id*, None when none is saved.

        Refused ``IO_ERROR`` when one is saved that cannot be read (a format
        this version does not read, its files gone).
        """
        record = self.cache.get(key)
        if record is None:
            folder = self.directory(section_id, key)
            if (folder / "record.json").exists():
                try:
                    record = DeformableRecord.load(folder)
                except ValueError as exc:
                    raise RefusedError(
                        RefusalCode.IO_ERROR,
                        f"{section_id}'s deformation cannot be read ({exc}); "
                        "nothing was drawn or fitted from it. Put the section "
                        "back on another registration, or undo the step that "
                        "applied it.",
                        id=section_id,
                    ) from exc
        if record is not None:
            self.put(key, record)
        return record

    def put(self, key: str, record: DeformableRecord) -> None:
        """Keep *record* in memory under *key*, rounded to storage precision when unsaved."""
        if record.saved_as is None:
            record.round_to_storage()
        record.saved_as = folder_name(key)
        with _STORE_LOCK:
            self.cache[key] = record
            self.cache.move_to_end(key)
            while len(self.cache) > memory_scaled(CACHE_BASE):
                self.cache.popitem(last=False)

    def save(self, section_id: str, key: str, record: DeformableRecord) -> Path:
        """Save *record* under *key* (parent first); keep one saved."""
        folder = self.directory(section_id, key)
        if not (folder / "record.json").exists():
            record.save(folder)
        record.saved_as = folder.name
        return folder

    def current(self, state: Stack, section: SectionRecord) -> DeformableRecord | None:
        """The section's applied record, when it still sits on its placement (:func:`applied`)
        and is saved; ``IO_ERROR`` for one saved that cannot be read."""
        held = applied(state, section)
        return None if held is None else self.get(section.id, held.key)

    def applied_record(self, state: Stack, section: SectionRecord) -> DeformableRecord | None:
        """:meth:`current`, but ``IO_ERROR`` when the section names a record that is not saved
        either: what an export or a point carried through the registration must not skip."""
        record = self.current(state, section)
        if record is None and applied(state, section) is not None:
            raise RefusedError(
                RefusalCode.IO_ERROR,
                f"{section.id}: its applied deformation record cannot be read",
                id=section.id,
            )
        return record


def applied(state: Stack, section: SectionRecord) -> DeformationRef | None:
    """The section's deformation while it still sits on the placement it was fitted on."""
    held = section.deformation
    if held is None or held.linear_key != linear_key(state, section):
        return None
    return held


def summary(record: DeformableRecord, previous: DeformableRecord | None) -> dict[str, Any]:
    """Compact per-candidate numbers: displacement, folds, flags."""
    footprint = record.footprint
    magnitude = displacement_in(record.field_mm, footprint)
    result: dict[str, Any] = {
        "displacement_mm": {
            "max": round(float(magnitude.max()), 3) if magnitude.size else 0.0,
            "median": round(float(np.median(magnitude)), 3) if magnitude.size else 0.0,
        },
        "fold_fraction": round(float(record.diagnostics.get("fold_fraction", 0.0)), 5),
    }
    if previous is not None and previous.field_mm.shape == record.field_mm.shape:
        step = displacement_in(record.field_mm - previous.field_mm, footprint)
        result["step_displacement_mm"] = {
            "max": round(float(step.max()), 3) if step.size else 0.0,
            "median": round(float(np.median(step)), 3) if step.size else 0.0,
        }
    flags: list[dict[str, Any]] = []
    for flag in sorted(
        record.diagnostics.get("flags", []), key=lambda item: item.get("code") not in SECTION_FLAGS
    ):
        if flag.get("code") == FitFlag.FOLDS:
            fold = cast("float", flag["fold_fraction"])
            flags.append({"code": FitFlag.FOLDS, "fold_fraction": round(fold, 5)})
            continue
        if flag.get("code") == FitFlag.DISPLACEMENT_OUTSIZED:
            flags.append(
                {
                    "code": FitFlag.DISPLACEMENT_OUTSIZED,
                    **{
                        key: round(float(flag[key]), 3)
                        for key in ("max_mm", "median_mm", "max_limit_mm", "median_limit_mm")
                    },
                }
            )
            continue
        ratio = flag.get("area_ratio")
        flags.append(
            {
                "code": flag["code"],
                "region": flag.get("acronym"),
                "area_ratio": None if ratio is None else round(float(ratio), 2),
            }
        )
    result["flags"] = flags[:MAX_FLAGS]
    if len(flags) > MAX_FLAGS:
        result["more_flags"] = len(flags) - MAX_FLAGS
    return result


def flag_words(summary: dict[str, Any]) -> str:
    """A fit's flags (:func:`summary`'s ``flags`` and ``more_flags``) in a line.

    Each code appears once, in order, a region flag with its regions
    (``FOLDS, REGION_VANISHED (CA1, DG), REGION_FOLDED (VL)``); "none" when
    there are none.
    """
    regions: dict[str, list[str]] = {}
    for flag in summary.get("flags") or []:
        named = regions.setdefault(str(flag.get("code")), [])
        if flag.get("region") and str(flag["region"]) not in named:
            named.append(str(flag["region"]))
    words = [f"{code} ({', '.join(named)})" if named else code for code, named in regions.items()]
    more = int(summary.get("more_flags") or 0)
    if more:
        words.append(f"{more} more")
    return ", ".join(words) or "none"


def reference(
    *,
    folder: Path | str,
    key: str,
    linear: str,
    record: DeformableRecord,
    step: JsonObject,
    previous: DeformationRef | None,
    numbers: JsonObject,
) -> DeformationRef:
    """What ``SectionRecord.deformation`` holds for an applied record.

    *folder* is the record's folder relative to the job folder. *step*
    describes this step (its ``start`` is ``current`` when it builds on
    *previous*, whose steps then come first, else ``linear``).
    """
    earlier: tuple[JsonObject, ...] = ()
    if previous is not None and step.get("start") == "current":
        earlier = previous.steps
    return DeformationRef(
        key=key,
        linear_key=linear,
        steps=(*earlier, step),
        record=str(folder),
        summary=numbers,
        inverse_source=record.inverse_source,
    )


def record_from_map(
    ctx: Workspace,
    frame: SectionFrame,
    native_xy: np.ndarray,
    *,
    method: str,
    provenance: dict[str, Any],
    native_parameters: dict[str, Any] | None = None,
    engine_version: str = "",
) -> DeformableRecord:
    """A deformation made elsewhere as an applied record on the fixed image grid of *frame*.

    *native_xy* ``(H, W, 2)`` is the full map from the fixed image grid's pixel
    centres to native atlas-plane pixels (``(W, H)`` is ``frame.fixed_size``),
    stored as the residual over the frame's linear placement. The record's
    engine is *method*, with *native_parameters* (what the engine ran at, in
    its own units) and *engine_version*; its provenance is *provenance* with
    the section's linear frame.
    """
    outcome = record_from_native_map(
        ctx.atlas,
        frame.placement,
        frame.spacing_mm,
        native_xy,
        engine=method,
        native_parameters=native_parameters,
        engine_version=engine_version,
    )
    outcome.provenance = {
        **provenance,
        "section_id": frame.section_id,
        "linear_frame": {
            "file_size": list(frame.file_size),
            "fit_size": list(frame.fixed_size),
            "fit_mm_per_px": frame.spacing_mm,
            "file_um_per_px": frame.file_um_per_px,
            "calibration_source": frame.calibration_source,
            "rotation_deg": frame.rotation_deg,
            "flip": frame.flip,
            "section_to_plane": frame.placement.section_to_plane.matrix.tolist(),
            "frame": "the oriented fit grid; not acquisition pixels",
        },
    }
    return outcome
