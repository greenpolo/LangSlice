"""What a fit was given and what it estimated itself: the two blocks every fit tool's reply and
every deformation record's provenance carry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

NO_MASK = "none"
SCRIPT_MASK = "script"
NATIVE_BRIGHTNESS = "1st-99th percentile inside the atlas outline to 0-1"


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
    mask: str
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
            "mask": self.mask,
            "damage": dict(self.damage),
            "restrict_to": list(self.restrict_to),
            "brightness": self.brightness,
            **({"channels": [dict(entry) for entry in self.channels]} if self.channels else {}),
        }
