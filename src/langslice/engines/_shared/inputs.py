"""What a fit records of what it read: its ``inputs`` block.

:func:`inputs_block` names the section image, atlas image, mask, damage and
regions a fit read (:mod:`langslice.engines.fit_inputs`), with the atlas image
it resolved to.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from langslice.core.atlas.images import resolve_image
from langslice.core.sections import images as images_
from langslice.core.stack.section import Section
from langslice.engines.fit_inputs import (
    NATIVE_BRIGHTNESS,
    InputsBlock,
    damage_block,
)

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.engines._shared.channels import Channel


def damage_margin_mm(workspace: Workspace) -> float:
    """The margin every native fit leaves around the marked damage regions, in
    millimetres at the atlas's brain size."""
    from langslice.core.geometry.mask_margins import EXCLUSION_MARGIN_MM

    return float(EXCLUSION_MARGIN_MM * workspace.brain_scale)


def inputs_block(
    workspace: Workspace,
    record: Section,
    *,
    section_image: str,
    atlas_image: str,
    mask: str,
    damage: Sequence[str],
    restrict_to: Sequence[str] = (),
    brightness: str = NATIVE_BRIGHTNESS,
    resolved: str | None = None,
    channels: Sequence[Channel] = (),
) -> InputsBlock:
    """What one native fit of *record* read, named: the section image (name,
    kind, file, digest), the atlas image as asked and as resolved, the section mask
    (``"none"`` or ``"script"``), the atlas-side damage, the regions the fit
    was restricted to and the *channels* it compared besides the first pair."""
    from langslice.core.atlas.images import nissl_note

    return InputsBlock(
        section_image=images_.read_image(workspace, record, section_image).payload(),
        atlas_image=atlas_image,
        atlas_image_resolved=resolved or resolve_image(workspace.atlas, atlas_image),
        mask=mask,
        damage=damage_block(list(damage), damage_margin_mm(workspace)),
        restrict_to=list(restrict_to),
        brightness=brightness,
        atlas_image_note=nissl_note(workspace.atlas, atlas_image),
        channels=[channel.payload() for channel in channels],
    )
