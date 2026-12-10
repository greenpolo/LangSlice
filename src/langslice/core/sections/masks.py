"""Section masks: where on a section a fit compares, saved per section.

A mask is a float16 weight image ``(H, W)`` in [0, 1] on the section's fit grid
(the oriented :func:`langslice.core.fits.frame.prepare_linear_registration`
frame at :data:`~langslice.core.fits.deformation.FIT_LONG_EDGE`). Two kinds,
both the three-class EM sorting of the section into tissue that matches the
atlas image, artifact and background
(:func:`langslice.core.fits.deformable.masks.em_weights`):

- ``em``: made by ``make_mask`` at the section's current registration
  (:func:`em_sorting`);
- ``fit``: copied from the applied deformation record's saved sorting
  (:func:`fit_weights`).

Nothing else: no threshold and no drawn mask. A mask is section-side; the
damage marks are atlas-side, always applied, and never mask the section.

A mask is a state entry (``Section.masks[name]``) plus a file
``sections/<stem>/masks/<name>.npz`` under the job folder holding ``weights``
(float16), ``grid`` (``[W, H]``) and ``made`` (ISO time). Files are never
deleted: undo hides the state reference, and a mask made again under a name
that exists gets a new file (``<name>.2.npz``) so the undone state still
finds its own. An entry records the digest of the section's registration it
was made at (:func:`registration_digest`); the mask is *stale* once that
differs.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from langslice.core.fits.deformation import linear_key
from langslice.core.sections.images import images_digest
from langslice.core.stack.images import MaskRef
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.runtime.files import atomic_file

NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
RESERVED_NAMES = ("none",)
KINDS = ("em", "fit")


class _Layout(Protocol):
    """The part of the job's layout a mask file needs (``job.layout.JobLayout``)."""

    folder: Path

    def masks_dir(self, section_id: str) -> Path: ...

    def relative(self, path: str | Path) -> str: ...

    def resolve(self, ref: str | Path) -> Path: ...


@dataclass(frozen=True, eq=False)
class MaskView:
    """A mask as a fit reads it: *weights* float32 on the fit grid, *stale*
    when the section's pixel grid changed since it was made (it was turned or
    flipped), *earlier_registration* when its registration (placement,
    deformation, section images, damage) changed since: information, never a refusal."""

    name: str
    kind: str
    weights: np.ndarray
    stale: bool
    params: dict[str, Any]
    left_out: float
    earlier_registration: bool = False


def registration_parts(state: Stack, section: Section) -> dict[str, Any]:
    """What ``tools.stale.section_inputs`` and :func:`registration_digest` both
    digest: the linear placement, the made images (their digests) and the
    damage marks."""
    return {
        "linear": linear_key(state, section),
        "images": images_digest(section),
        "damage": {"regions": list(section.damaged_regions)},
    }


def registration_digest(state: Stack, section: Section) -> str:
    """A digest of what a mask of *section* depends on: its linear placement,
    its made images, its damage marks and its applied deformation. The same
    content as ``tools.stale.section_inputs(..., deformation=True)``, which a
    mask stores at creation (core cannot import ops)."""
    held = {**registration_parts(state, section), "deformation": section.deformation_key}
    text = json.dumps(held, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def grid_digest(section: Section) -> str:
    """A digest of what gives a mask's pixels their meaning: the section and how
    its image is oriented (the mask lives on that oriented grid), nothing about
    where the atlas sits."""
    held = {"id": section.id, "rotation_deg": section.rotation_deg, "flip": bool(section.flip)}
    return hashlib.sha256(json.dumps(held, sort_keys=True, default=str).encode()).hexdigest()


def is_stale(state: Stack, section: Section, entry: MaskRef) -> bool:
    """Whether the section's pixel grid differs from the one *entry* was made on."""
    return entry.inputs != grid_digest(section)


def made_earlier(state: Stack, section: Section, entry: MaskRef) -> bool:
    """Whether the section's registration differs from the one *entry* was made at."""
    return (entry.registration or "") != registration_digest(state, section)


def mask_rows(state: Stack, section: Section) -> list[dict[str, Any]]:
    """``[{name, kind, stale, earlier_registration}]`` of *section*'s masks
    (the status rows)."""
    return [
        {
            "name": name,
            "kind": entry.kind,
            "stale": is_stale(state, section, entry),
            "earlier_registration": made_earlier(state, section, entry),
        }
        for name, entry in section.masks.items()
    ]


def _gray(image: np.ndarray) -> np.ndarray:
    """*image* as float32 brightness in [0, 1]: uint8 scaled, colour averaged."""
    array = np.asarray(image)
    scaled = array.astype(np.float32) / (255.0 if array.dtype == np.uint8 else 1.0)
    if scaled.ndim == 3:
        scaled = scaled[..., :3].mean(axis=-1)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def _file_for(layout: _Layout, section: Section, name: str) -> Path:
    folder = layout.masks_dir(section.id)
    path = folder / f"{name}.npz"
    version = 1
    while path.exists():
        version += 1
        path = folder / f"{name}.{version}.npz"
    return path


def write_mask(
    layout: _Layout,
    section: Section,
    name: str,
    weights: np.ndarray,
    facts: MaskRef,
) -> MaskRef:
    """Save *weights* as *section*'s mask *name* and return its state entry
    (also set as ``section.masks[name]``): *facts* with the file written.
    *facts* carries ``kind`` (``em`` or ``fit``), ``section_image``,
    ``atlas_image`` (resolved), ``params``, ``inputs`` (:func:`grid_digest` at
    creation), ``registration`` (:func:`registration_digest` at creation) and
    ``left_out``. ``ValueError`` for a bad name, kind or weights."""
    if not NAME_PATTERN.match(name) or name in RESERVED_NAMES:
        raise ValueError(
            f"A mask name is letters, digits, - and _ (up to 40, not "
            f"{', '.join(RESERVED_NAMES)}); got {name!r}"
        )
    kind = facts.kind
    if kind not in KINDS:
        raise ValueError(f"A mask kind is one of {list(KINDS)}; got {kind!r}")
    array = np.asarray(weights)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("A mask is a finite (H, W) weight image")
    stored = np.clip(array.astype(np.float32), 0.0, 1.0).astype(np.float16)
    path = _file_for(layout, section, name)
    with atomic_file(path) as handle:
        np.savez_compressed(
            handle,
            weights=stored,
            grid=np.array([stored.shape[1], stored.shape[0]]),
            made=np.array(datetime.now(UTC).isoformat()),
        )
    entry = facts.model_copy(update={"file": layout.relative(path)})
    section.masks[name] = entry
    return entry


def read_mask(job_folder: str | Path, state: Stack, section: Section, name: str) -> MaskView:
    """The mask *name* of *section*. ``KeyError`` (the op's ``NOT_FOUND``) when
    the section has none by that name; ``ValueError`` when its file cannot be
    read."""
    entry = section.masks[name]
    path = Path(job_folder) / entry.file
    try:
        with np.load(path) as data:
            weights = np.asarray(data["weights"], dtype=np.float32)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"{section.id}'s mask {name!r} cannot be read ({path}): {exc}") from exc
    return MaskView(
        name=name,
        kind=entry.kind,
        weights=weights,
        stale=is_stale(state, section, entry),
        params=dict(entry.params),
        earlier_registration=made_earlier(state, section, entry),
        left_out=float(entry.left_out),
    )


def section_weights(mask: MaskView | None) -> np.ndarray | None:
    """The weights a fit takes (``prepare_fit(section_weights=)``): the mask's,
    or None for no mask."""
    return None if mask is None else mask.weights
