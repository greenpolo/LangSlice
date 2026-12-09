"""What a fit records of what it read: its ``inputs`` and ``estimated`` blocks.

:func:`inputs_block` names the section image, atlas image, mask, damage and
regions a fit read (:mod:`langslice.core.fits.inputs`), with the atlas image
it resolved to; :func:`estimated_block` what the fit estimated;
:func:`refuse_unknown_inputs` refuses a call that names an image or mask the
sections do not have, before anything runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from langslice.core.atlas.images import resolve_image
from langslice.core.fits import deformation
from langslice.core.fits.inputs import (
    NATIVE_BRIGHTNESS,
    EstimatedBlock,
    InputsBlock,
    damage_block,
    mask_block,
)
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.sections import images as images_
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.tools.changing import masks as ops_masks
from langslice.tools.changing.images import check_image

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


def damage_margin_mm(workspace: Workspace) -> float:
    """The margin every native fit leaves around the marked damage regions, in
    millimetres at the atlas's brain size."""
    from langslice.core.fits.deformable.masks import EXCLUSION_MARGIN_MM

    return float(EXCLUSION_MARGIN_MM * workspace.brain_scale)


def inputs_block(
    state: Stack,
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
) -> InputsBlock:
    """What one native fit of *record* read, named: the section image (name,
    kind, file, digest), the atlas image as asked and as resolved, the section mask
    (``"none"`` or its name, kind and staleness), the atlas-side damage and
    the regions the fit was restricted to."""
    from langslice.core.atlas.images import nissl_note, resolve_image

    entry = record.masks.get(mask) if mask != ops_masks.NO_MASK else None
    kind = None if entry is None else entry.kind
    held = mask_block()
    if mask != ops_masks.NO_MASK:
        held = mask_block(mask, kind, False, ops_masks.made_earlier(state, record, mask))
    return InputsBlock(
        section_image=images_.read_image(workspace, record, section_image).payload(),
        atlas_image=atlas_image,
        atlas_image_resolved=resolved or resolve_image(workspace.atlas, atlas_image),
        mask=held,
        damage=damage_block(list(damage), damage_margin_mm(workspace)),
        restrict_to=list(restrict_to),
        brightness=brightness,
        atlas_image_note=nissl_note(workspace.atlas, atlas_image),
    )


def estimated_block(record: deformation.DeformableRecord) -> EstimatedBlock | None:
    """What the engine estimated for itself on *record*: its own sorting of the
    section (saved with the deformation) and the fraction of the placed footprint
    it left out; None when it estimated nothing."""
    weights = getattr(record, "weights", None)
    if weights is None:
        return None
    footprint = np.asarray(record.footprint, dtype=bool)
    sorted_out = np.asarray(weights, dtype=np.float32) < 0.5
    inside = (
        sorted_out[footprint]
        if footprint.shape == sorted_out.shape and footprint.any()
        else sorted_out.ravel()
    )
    return EstimatedBlock(
        sorting="saved with the deformation; make_mask source fit",
        left_out_fraction=round(float(inside.mean()), 4) if inside.size else 0.0,
    )


def resolved_atlas_image(workspace: Workspace, atlas_image: str) -> str:
    """Return the atlas image a fit reads, resolved for the atlas.

    Parameters
    ----------
    workspace
        The job's workspace, whose atlas resolves the name.
    atlas_image
        The name a call gave (``nissl`` resolves per atlas).

    Returns
    -------
    str
        The atlas's own image name.
    """
    return resolve_image(workspace.atlas, atlas_image)


def refuse_unknown_inputs(
    job: Job,
    workspace: Workspace,
    records: Sequence[Section],
    section_image: object,
    mask: object,
) -> str:
    """The section image a fit reads, after checking every one of *records* has
    it and has the mask *mask* unless it is ``"none"``
    (``NOT_FOUND`` for either); a stale mask is the section's own row, later."""
    image = check_image(job, workspace, records, section_image)
    label = mask_label(mask)
    if label != ops_masks.NO_MASK:
        lacking = [record.id for record in records if label not in record.masks]
        if lacking:
            named = ", ".join(lacking)
            raise Refused(
                RefusalCode.NOT_FOUND,
                sections=lacking,
                message=f"No mask {label!r} on {named}"
                + job.spec.tools_on.say(
                    "make_mask",
                    "; make it with make_mask",
                    "; status lists each section's masks",
                )
                + ".",
            )
    return image


def mask_label(mask: object) -> str:
    return str(mask or ops_masks.NO_MASK).strip()
