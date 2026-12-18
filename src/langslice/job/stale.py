"""What a long operation's result depends on, per section: checked before it applies."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.images import images_digest
from langslice.core.stack.record_store import linear_key
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack


def section_inputs(
    state: Stack,
    record: SectionRecord,
    *,
    deformation: bool = False,
) -> str:
    """A digest of what a fit of *record* reads (placement, images, damage, *deformation*)."""
    held: dict[str, Any] = {
        "linear": linear_key(state, record),
        "images": images_digest(record),
        "damage": {"regions": list(record.damaged_regions)},
    }
    if deformation:
        held["deformation"] = record.deformation_key
    text = json.dumps(held, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def stale_refusal() -> RefusedError:
    """The ``STALE_INPUT`` refusal of a section whose inputs changed meanwhile."""
    return RefusedError(
        RefusalCode.STALE_INPUT,
        "This section's placement, images or deformation changed while the "
        "fit ran; nothing was written for it. Run the fit again.",
    )
