"""What a fit was given and what it estimated itself: the two blocks every fit
tool's reply and every deformation record's provenance carry.

``inputs`` names what the engine read: the section image (``{name, kind, file,
digest}``, :meth:`langslice.core.sections.images.ImageView.payload`), the atlas
image as asked and as resolved, the section mask (always an object: the name,
``"none"`` for no mask, its kind and staleness), the atlas-side damage marks,
the regions the fit was restricted to and the engine's own brightness scaling
in words. ``estimated`` names what the engine worked out by itself (its own
sorting of the section and the fraction it left out), or is null. Both name
what was used and nothing about quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

NATIVE_BRIGHTNESS = "1st-99th percentile inside the atlas outline to 0-1"


def mask_block(
    name: str = "none",
    kind: str | None = None,
    stale: bool = False,
    earlier_registration: bool = False,
) -> dict[str, Any]:
    """The mask entry of ``inputs``, one shape whether a mask was used or not: ``name``
    (``"none"`` when the fit read no section mask), ``kind`` (``em`` / ``fit``, null for
    none), ``stale`` and ``earlier_registration``."""
    return {
        "name": name,
        "kind": kind,
        "stale": bool(stale),
        "earlier_registration": bool(earlier_registration),
    }


def damage_block(regions: list[str] | tuple[str, ...], margin_mm: float) -> dict[str, Any]:
    """The damage entry of ``inputs``: the atlas-side regions left out of the
    fit and the margin around them, always applied, never on the section side."""
    return {"regions": list(regions), "margin_mm": float(margin_mm), "side": "atlas"}


@dataclass(frozen=True)
class InputsBlock:
    """What one fit read, for one section: *channels* the pairs it compared
    besides the first (section image, atlas image, weight, metric)."""

    section_image: dict[str, Any]
    atlas_image: str
    atlas_image_resolved: str
    mask: dict[str, Any]
    damage: dict[str, Any]
    restrict_to: list[str] = field(default_factory=list)
    brightness: str = NATIVE_BRIGHTNESS
    atlas_image_note: str | None = None
    channels: list[dict[str, Any]] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        return {
            "section_image": dict(self.section_image),
            "atlas_image": self.atlas_image,
            "atlas_image_resolved": self.atlas_image_resolved,
            **({"atlas_image_note": self.atlas_image_note} if self.atlas_image_note else {}),
            "mask": dict(self.mask),
            "damage": dict(self.damage),
            "restrict_to": list(self.restrict_to),
            "brightness": self.brightness,
            **({"channels": [dict(entry) for entry in self.channels]} if self.channels else {}),
        }


@dataclass(frozen=True)
class EstimatedBlock:
    """What an engine worked out itself: where its own sorting is saved, and
    the fraction of the section it left out."""

    sorting: str | None = None
    left_out_fraction: float | None = None

    def payload(self) -> dict[str, Any]:
        return {"sorting": self.sorting, "left_out_fraction": self.left_out_fraction}
