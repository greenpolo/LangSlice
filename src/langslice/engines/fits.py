"""LangSlice's engines as library calls: ``langslice.engines.elastix`` and
``langslice.engines.fireants``.

Each takes one section or many, the masks a script made
(:class:`~langslice.plugins.masks.SectionMask`,
:class:`~langslice.plugins.masks.AtlasMask`) and, for the Elastix affine,
candidate planes, and returns :class:`~langslice.plugins.proposals.Proposals`:
every fit as a proposal not written, and every candidate that failed with the
refusal that says why. ``job.write`` writes what the script keeps.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.refusal import RefusalCode, Refused
from langslice.plugins.proposals import Failed, Proposals

if TYPE_CHECKING:
    from langslice.plugins.proposal import Proposal
    from langslice.plugins.section import Section

Plane = tuple[float | None, tuple[float, float] | None]


def _sections(sections: Any) -> list[Section]:
    from langslice.plugins.section import Section

    held = [sections] if isinstance(sections, Section) else list(sections)
    if not held or not all(isinstance(item, Section) for item in held):
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            "sections is a Section or a list of them (job.section(name), job.sections)",
        )
    return held


def _planes(at: Any) -> list[Plane]:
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
    for item in at if isinstance(at, Iterable) else [at]:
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


def _run(
    sections: Any,
    planes: list[Plane],
    fit: Any,
) -> Proposals:
    made: list[Proposal] = []
    failed: list[Failed] = []
    for section in _sections(sections):
        for position, angles in planes:
            try:
                made.append(fit(section, position, angles))
            except Refused as refusal:
                failed.append(Failed(section.id, position, angles, refusal))
    return Proposals(tuple(made), tuple(failed))


def elastix(
    sections: Any,
    *,
    at: Any = None,
    mask: Any = "none",
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    edges: bool = True,
    marked: bool = True,
) -> Proposals:
    """The Elastix affine of each section at each candidate plane, from the
    section's current transform, as transform proposals not written.

    *sections* is a ``Section`` or a list of them; *at* is None (each
    section's own plane), a position in millimetres or several, ``(position_mm,
    (pitch_deg, yaw_deg))`` pairs, or ``job.atlas.planes(...)``: every
    section is fitted at every plane, and each proposal holds there
    (``proposal.at_position_mm``, ``proposal.picture()``); keep one by writing
    it with ``section.placed_at(position_mm)``. *mask* is a ``SectionMask``
    (or a saved mask's name), *atlas_mask* an ``AtlasMask``; the rest are the
    ``elastix_affine`` tool's settings. A candidate that fails is in
    ``.failed`` with its refusal; the others are still returned."""
    planes = _planes(at)

    def fit(section: Section, position: float | None, angles: Any) -> Proposal:
        return section.fit(
            "elastix_affine",
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=_mask_for(mask, section),
            atlas_mask=atlas_mask if atlas_mask is None else _for(atlas_mask, section),
            edges=edges,
            marked=marked,
            position_mm=position,
            angles=angles,
        )

    return _run(sections, planes, fit)


def fireants(
    sections: Any,
    *,
    mask: Any = "none",
    atlas_mask: Any = None,
    restrict_to: Sequence[str] = (),
    exclude: Sequence[str] = (),
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    smoothness_um: float = 80.0,
    metric: str = "mutual_information",
    detail: str = "standard",
    start: str = "linear",
    edges: bool = True,
    marked: bool = True,
) -> Proposals:
    """FireANTs SyN on each section at its written placement, as deformation
    proposals not written. *mask* and *atlas_mask* as :func:`elastix`
    (a dict ``{section id: mask}`` gives each section its own); the rest are
    the ``fireants_syn`` tool's settings."""

    def fit(section: Section, _position: float | None, _angles: Any) -> Proposal:
        return section.fit(
            "fireants_syn",
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=_mask_for(mask, section),
            atlas_mask=atlas_mask if atlas_mask is None else _for(atlas_mask, section),
            smoothness_um=smoothness_um,
            metric=metric,
            detail=detail,
            start=start,
            edges=edges,
            marked=marked,
        )

    return _run(sections, [(None, None)], fit)


def _mask_for(value: Any, section: Section) -> Any:
    """The section mask a fit of *section* takes: *value* as it is, its entry
    for the section when it is a dict, ``"none"`` when the dict has none."""
    if isinstance(value, str):
        return value
    held = _for(value, section)
    return "none" if held is None else held


def _for(value: Any, section: Section) -> Any:
    """*value*, or its entry for *section* when it is a dict of section ids
    (each section's own mask); a section without one gets none."""
    if isinstance(value, dict):
        return value.get(section.id)
    return value


def spomialign(
    sections: Any,
    *,
    fit: str = "transform",
    rigid: bool = False,
    mask: Any = "none",
    section_image: str = "preprocessed",
    atlas_image: str = "nissl",
    smoothness_um: float = 150.0,
    matches: int = 5000,
) -> Proposals:
    """SPOmiAlign (feature matching with RoMa) on each section at its written
    placement, every section in one model load, as proposals not written:
    ``fit`` ``transform`` (an affine, or a rigid one with *rigid*) or ``warp``
    (a deformation on the section's linear placement, or on the deformation it
    holds). *mask* is a ``SectionMask``, a dict of them by section id, or a
    saved mask's name; matches outside it are dropped. The rest are the
    ``spomialign`` tool's settings."""
    from langslice.engines._spomialign.landing import proposals
    from langslice.engines._spomialign.settings import Options

    held = _sections(sections)
    weights = None
    if not isinstance(mask, str):
        weights = {
            section.id: np.asarray(own.weights, dtype=np.float32)
            for section in held
            if (own := _for(mask, section)) is not None
        }
    made, failed = proposals(
        held[0].context(),
        Options.from_config(None),
        [section.id for section in held],
        fit=fit,
        rigid=rigid,
        section_image=section_image,
        atlas_image=atlas_image,
        mask=mask if isinstance(mask, str) else "none",
        smoothness_um=smoothness_um,
        matches=matches,
        weights=weights,
    )
    return Proposals(
        tuple(made), tuple(Failed(name, None, None, refusal) for name, refusal in failed)
    )
