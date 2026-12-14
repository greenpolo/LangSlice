"""A section's deformation as the job keeps it: grid, records, summary.

What every deformable fit and the job share, whichever engine made the field:

- the fit grid (:func:`fit_grid`): the section's oriented render at
  :data:`FIT_LONG_EDGE` with its linear placement
  (:func:`langslice.core.fits.frame.prepare_linear_registration`), and the
  image a fit reads on it (:func:`section_image`: one of the section's images,
  :mod:`langslice.core.sections.images`, a raw channel, ``preprocessed`` or
  another made image, by name);
- :class:`RecordStore`: records cached in memory and saved under the section's
  folder (``deformable/<key>/``, each step's parent a sibling folder it names),
  loaded back to fit on top of and for placement pictures;
- :func:`linear_key` and :func:`clear_stale`: a deformation lives on top of
  the linear placement it was fitted at, and any change to that placement
  drops it;
- :func:`summary` and :func:`flag_words`: a record's displacement, folds and
  flags in a reply's words; :func:`reference`: what ``Section.deformation``
  holds; :func:`record_from_map`: a map made elsewhere as a record.

The FireANTs fit that fills the store is :mod:`langslice.engines._fireants`.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image

from langslice.core.fits.deformable.building import (
    warp_from_native_map,
)
from langslice.core.fits.deformable.geometry import Placement, placement_from_handoff
from langslice.core.fits.deformable.record import DeformableRecord
from langslice.core.fits.flags import SECTION_FLAGS, FitFlag
from langslice.core.fits.frame import digest, params_after_grid_step
from langslice.core.jsonable import JsonObject
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections import images
from langslice.core.stack.affine import affine_fields
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.runtime.machine import memory_scaled

FIT_LONG_EDGE = 1536
DETAIL_LEVEL = "standard"
CACHE_BASE = 8
MAX_FLAGS = 12
_STORE_LOCK = threading.Lock()


def linear_key(state: Stack, section: Section) -> str:
    """Identity of the section's linear placement: what a warp is fitted on."""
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


@dataclass
class Grid:
    """One section's fit grid: its linear placement and the default image.

    ``working_size`` and ``working_to_image`` say how the grid resizes the
    working frame the six stored numbers are normalized against
    (:class:`langslice.core.fits.frame.LinearRegistrationInput`); None when
    the grid is that frame.
    """

    record: Section
    placement: Placement
    handoff: dict[str, Any]
    image: Image.Image
    working_size: tuple[int, int] | None = None
    working_to_image: np.ndarray | None = None

    def params_after(
        self,
        start_params: Sequence[float],
        step: np.ndarray,
    ) -> list[float]:
        """Store the grid placement *step* finds from *start_params*.

        Parameters
        ----------
        start_params : Sequence[float]
            The six numbers the grid was placed by.
        step : numpy.ndarray
            3x3 on the grid's ``[x, y, 1]``: a grid pixel to where it met
            the atlas under the start.

        Returns
        -------
        list[float]
            The six normalized numbers of the placement ``inv(step) @``
            the grid's, by
            :func:`~langslice.core.fits.frame.params_after_grid_step`.
        """
        width, height = self.image.size
        size = self.working_size or (int(width), int(height))
        to_image = np.eye(3) if self.working_to_image is None else self.working_to_image
        return params_after_grid_step(start_params, size, to_image, step)


def fit_grid(
    state: Stack,
    ctx: Workspace,
    section: Section,
    params: Sequence[float] | None = None,
) -> Grid:
    """The section's fit grid (``ValueError`` without a usable linear placement).

    *params* stand in for the written transform's six numbers
    (an Elastix fit starts from them).
    """
    from langslice.core.fits.frame import prepare_linear_registration

    prepared = prepare_linear_registration(
        state, ctx, section.id, long_edge=FIT_LONG_EDGE, params=params
    )
    return Grid(
        record=section,
        placement=placement_from_handoff(prepared),
        handoff=dict(prepared.metadata),
        image=prepared.image,
        working_size=prepared.working_size,
        working_to_image=prepared.working_to_image,
    )


def _on_grid(image: Image.Image, grid: Grid) -> Image.Image:
    return (
        image
        if image.size == grid.image.size
        else image.resize(grid.image.size, Image.Resampling.BILINEAR)
    )


def section_image(
    ctx: Workspace,
    state: Stack,
    grid: Grid,
    name: str,
) -> tuple[Image.Image, Any]:
    """``(image, identity)`` of section image *name* a fit reads, on the fit
    grid (:mod:`langslice.core.sections.images`: a raw channel,
    ``preprocessed``
    or another made image, drawn as
    :func:`langslice.core.sections.renders.render_slice`
    draws it at :data:`FIT_LONG_EDGE`). *identity* names it for the record
    cache: ``{name, kind, digest}``, so a fit is not reused after the image is
    made again.
    ``ValueError`` for a name the section lacks.
    """
    from langslice.core.sections.renders import render_slice

    record = grid.record
    if images.kind_of(ctx, record, name) is None:
        raise ValueError(
            f"{record.id} has no section image {name!r}; its images: "
            f"{', '.join(images.image_names(ctx, record))}"
        )
    image = render_slice(ctx, record, long_edge=FIT_LONG_EDGE, look={"image": name})
    return _on_grid(image, grid), images.identity(ctx, record, name)


def folder_name(key: str) -> str:
    """The folder a record of *key* is saved in: the key's first 24 hex digits."""
    return key[:24]


@dataclass
class RecordStore:
    """Fitted records by input key (memory, most recent first) and on disk.

    On disk a record is ``<folder>/<key[:24]>``: *folder_of* gives a
    section's folder (the job's ``sections/<name>/deformable``); without it,
    ``<root>/<section filename>``. A record's parent is a sibling folder
    there, named in its ``record.json`` (:meth:`DeformableRecord.save`).
    Nothing removes a saved record: undo returns to a parent's key, and a
    child reads its parent from the folder.

    A record put here is rounded to the precision it is saved at
    (:meth:`DeformableRecord.round_to_storage`), so a record from memory and
    the same record read back are equal, and a fit built on either is the same.
    """

    root: Path
    cache: OrderedDict[str, DeformableRecord] = field(default_factory=OrderedDict)
    folder_of: Callable[[str], Path] | None = None

    def directory(self, section_id: str, key: str) -> Path:
        if self.folder_of is not None:
            return Path(self.folder_of(section_id)) / folder_name(key)
        name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(section_id).name)
        return self.root / name / folder_name(key)

    def get(self, section_id: str, key: str) -> DeformableRecord | None:
        """Return the record saved under *key*.

        Parameters
        ----------
        section_id
            The section's filename.
        key
            The record's key.

        Returns
        -------
        DeformableRecord or None
            The record; None when none is saved. Refused
            ``IO_ERROR`` when one is saved that cannot be read
            (a format this version does not read, its files gone).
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
        if record.saved_as is None:
            record.round_to_storage()
        record.saved_as = folder_name(key)
        with _STORE_LOCK:
            self.cache[key] = record
            self.cache.move_to_end(key)
            while len(self.cache) > memory_scaled(CACHE_BASE):
                self.cache.popitem(last=False)

    def save(self, section_id: str, key: str, record: DeformableRecord) -> Path:
        """Save *record* under *key* (its parent first, when that is not saved
        beside it); a record already saved there is kept."""
        folder = self.directory(section_id, key)
        if not (folder / "record.json").exists():
            record.save(folder)
        record.saved_as = folder.name
        return folder

    def current(self, state: Stack, section: Section) -> DeformableRecord | None:
        """The section's applied record, when it still sits on its placement."""
        held = section.deformation
        if held is None or held.linear_key != linear_key(state, section):
            return None
        return self.get(section.id, held.key)


def summary(record: DeformableRecord, previous: DeformableRecord | None) -> dict[str, Any]:
    """Compact per-candidate numbers: displacement, folds, flags."""
    footprint = record.footprint
    magnitude = np.linalg.norm(record.field_mm, axis=-1)[footprint]
    result: dict[str, Any] = {
        "displacement_mm": {
            "max": round(float(magnitude.max()), 3) if magnitude.size else 0.0,
            "median": round(float(np.median(magnitude)), 3) if magnitude.size else 0.0,
        },
        "fold_fraction": round(float(record.diagnostics.get("fold_fraction", 0.0)), 5),
    }
    if previous is not None and previous.field_mm.shape == record.field_mm.shape:
        step = np.linalg.norm(record.field_mm - previous.field_mm, axis=-1)[footprint]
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
    """A fit's flags (:func:`summary`'s ``flags`` and ``more_flags``) in a
    line: each code once, in order, a region flag with its regions
    (``FOLDS, REGION_VANISHED (CA1, DG), REGION_FOLDED (VL)``); "none"
    when there are none."""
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
    """What ``Section.deformation`` holds for an applied record.

    *folder* is where the record lives as the job stores it: relative to the
    job folder (the caller makes it so). *step* describes this step (its
    ``start`` is ``current`` when it builds on *previous*, whose steps then
    come first, else ``linear``).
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
    grid: Grid,
    native_xy: np.ndarray,
    *,
    method: str,
    provenance: dict[str, Any],
    native_parameters: dict[str, Any] | None = None,
    engine_version: str = "",
) -> DeformableRecord:
    """A deformation made elsewhere as an applied record on *grid*: *native_xy*
    ``(H, W, 2)`` is the full map from the fit grid's pixel centres to native
    atlas-plane pixels (``(H, W)`` the grid image's size), stored as the residual
    over the grid's linear placement
    (:func:`langslice.core.fits.deformable.building.warp_from_native_map`). The record's
    engine is *method*, with *native_parameters* (what the engine ran at, in
    its own units) and *engine_version*; its provenance is *provenance* with
    the section grid's facts."""
    outcome = warp_from_native_map(
        ctx.atlas,
        grid.placement,
        native_xy,
        DETAIL_LEVEL,
        engine=method,
        native_parameters=native_parameters,
        engine_version=engine_version,
    )
    outcome.provenance = {
        **provenance,
        "section_id": grid.record.id,
        "linear_handoff": grid.handoff,
        "section_grid": {
            "size": list(grid.image.size),
            "long_edge": FIT_LONG_EDGE,
            "frame": "oriented rendered section, unframed; not acquisition "
            "pixels (see linear_handoff)",
        },
    }
    return outcome
