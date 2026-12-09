"""What every engine call of :mod:`langslice.engines` shares: the sections
and candidate planes it is given, the masks it takes, and the batch of
proposals and failed candidates it returns."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.plain import plain
from langslice.core.refusal import RefusalCode, Refused
from langslice.library.proposals import Failed, Proposals

if TYPE_CHECKING:
    from langslice.core.stack.section import Section as SectionRecord
    from langslice.library.proposal import Proposal
    from langslice.library.section import Reach, Section


SCRIPT_MASK = "script"


def section_mask(mask: Any, record: SectionRecord) -> tuple[str, np.ndarray | None]:
    """*mask* as a fit takes it: ``("none" or a saved mask's name, None)``, or
    a :class:`~langslice.library.masks.SectionMask` of the script's as
    ``("script", its weights)``. Anything else is ``BAD_ARGUMENT``."""
    from langslice.library.masks import SectionMask

    if isinstance(mask, SectionMask):
        if mask.section_id != record.id:
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                f"the mask belongs to {mask.section_id}, not {record.id}",
            )
        return SCRIPT_MASK, np.asarray(mask.weights, dtype=np.float32)
    if isinstance(mask, str):
        return mask.strip() or "none", None
    raise Refused(
        RefusalCode.BAD_ARGUMENT,
        "mask is 'none', the name of one of the section's masks, or a SectionMask",
    )


def atlas_left_out(reach: Reach, record: SectionRecord, atlas_mask: Any) -> np.ndarray | None:
    """A script's :class:`~langslice.library.masks.AtlasMask` as the native
    plane pixels a fit leaves out (its margin is the fit's own); None for none."""
    from langslice.library.masks import AtlasMask
    from langslice.library.section import section_of

    if atlas_mask is None:
        return None
    if not isinstance(atlas_mask, AtlasMask):
        raise Refused(RefusalCode.BAD_ARGUMENT, "atlas_mask is an AtlasMask or None")
    return atlas_mask.on(section_of(reach, record), margin=False)


Plane = tuple[float | None, tuple[float, float] | None]


def sections_of(sections: Any) -> list[Section]:
    """*sections* (a ``Section`` or a list of them) as a list; anything else
    is ``BAD_ARGUMENT``."""
    from langslice.library.section import Section

    held = [sections] if isinstance(sections, Section) else list(sections)
    if not held or not all(isinstance(item, Section) for item in held):
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            "sections is a Section or a list of them (job.section(name), job.sections)",
        )
    return held


def candidate_planes(at: Any) -> list[Plane]:
    """*at* as candidate planes: None (the section's own), a position or many
    (millimetres), ``(position_mm, (pitch_deg, yaw_deg))`` pairs, or atlas planes."""
    if at is None:
        return [(None, None)]
    from langslice.core.atlas.planes import AtlasPlanes

    if isinstance(at, AtlasPlanes):
        positions = np.broadcast_to(at.position_mm, at.batch_shape).reshape(-1)
        pitch = np.broadcast_to(at.pitch_deg, at.batch_shape).reshape(-1)
        yaw = np.broadcast_to(at.yaw_deg, at.batch_shape).reshape(-1)
        return [
            (float(mm), (float(p), float(y)))
            for mm, p, y in zip(positions.tolist(), pitch.tolist(), yaw.tolist(), strict=True)
        ]
    if isinstance(at, (int, float)):
        return [(float(at), None)]
    planes: list[Plane] = []
    for given in at if isinstance(at, Iterable) else [at]:
        item = plain(given)
        if isinstance(item, (int, float)):
            planes.append((float(item), None))
        elif isinstance(item, Sequence) and len(item) == 2:
            position, angles = item
            planes.append(
                (
                    None if position is None else float(position),
                    None if angles is None else (float(angles[0]), float(angles[1])),
                )
            )
        else:
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                "at is a position (mm), a list of them, (position_mm, (pitch, yaw)) pairs "
                f"or atlas planes; got {item!r}",
            )
    return planes


def fit_each(
    sections: Any,
    planes: list[Plane],
    fit: Any,
) -> Proposals:
    """``fit(section, position_mm, angles)`` for every section at every plane:
    the proposals made, and each candidate refused with its refusal."""
    made: list[Proposal] = []
    failed: list[Failed] = []
    for section in sections_of(sections):
        for position, angles in planes:
            try:
                made.append(fit(section, position, angles))
            except Refused as refusal:
                failed.append(Failed(section.id, position, angles, refusal))
    return Proposals(tuple(made), tuple(failed))


def mask_for(value: Any, section: Section) -> Any:
    """The section mask a fit of *section* takes: *value* as it is, its entry
    for the section when it is a dict, ``"none"`` when the dict has none."""
    if isinstance(value, str):
        return value
    held = for_section(value, section)
    return "none" if held is None else held


def for_section(value: Any, section: Section) -> Any:
    """*value*, or its entry for *section* when it is a dict of section ids
    (each section's own mask); a section without one gets none."""
    if isinstance(value, dict):
        return value.get(section.id)
    return value
