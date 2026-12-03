"""The job statement's "Run facts:": what the agent is told about this stack.

Each fact is a template below, one bullet each, its slots filled from the
run; :func:`run_facts` chooses which stand. A fact that names a tool or an
option is written with what it needs (:mod:`langslice.job.settings.needs`)
and built for what the job switches off; the user's own words (the
facts, the hemisphere cue) are never changed.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import cast

from langslice.core.atlas.details import atlas_description
from langslice.core.atlas.images import (
    AUGMENTED_ATLAS,
    BORROWED_NISSL,
    NISSL,
)
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.fits.deformation import engine_available
from langslice.core.pictures.options import BORDERS
from langslice.core.pictures.sizes import MIN_RESOLUTION
from langslice.core.sections.cells import CellChannel
from langslice.core.sections.images import opening_source, opening_words
from langslice.core.stack.section import INITIAL
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.job.settings import frozen as freeze
from langslice.job.settings.spec import MAX_PARALLEL_TRANSFORMS, JobSpec
from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.descriptions.looking import cell_fit_words

Channels = list[str] | dict[str, list[str]]

PLANE_AXIS_LABEL: dict[str, str] = {
    "coronal": "AP",
    "sagittal": "ML",
    "horizontal": "DV",
}

RANGE = (
    "- Positions are {axis} millimetres along the slicing axis, {low:.2f} to "
    "{high:.2f}: {low:.2f} is the {low_end} edge of the atlas, and positions "
    "increase toward {high_end}."
)
INTERVAL = "- Section interval: {interval:.3f} mm centre to centre{thickness}."
THICKNESS = ", sections {:.3f} mm thick"
NO_INTERVAL = "- Section interval: not given."
STACK_ANGLES = "- Cutting angles: pitch {pitch:.2f} deg, yaw {yaw:.2f} deg, as supplied."
STARTING_ANGLES = (
    "- Cutting angles: pitch {pitch:.2f} deg, yaw {yaw:.2f} deg, a starting "
    "setting, not a measurement of this brain."
)


def mixed_angles(on: ToolsOn) -> str:
    """The fact on a stack whose sections' cutting angles differ."""
    one_angle = on.say("position_sections", " position_sections sets one angle for every section.")
    return (
        "- Cutting angles: these differ between sections, as supplied; each "
        f"status row carries its own cutting_angles_deg.{one_angle}"
    )


ALL_INITIAL = (
    "- The starting positions are placeholders, spaced evenly in filename "
    "order: they are not estimates of where the sections are."
)
INITIAL_POSITIONS = (
    "- {initial} of {count} sections are still at their placeholder starting "
    "position (position_source `initial` in status)."
)
SET_POSITIONS = "- Every section's position was supplied or written."
DAMAGED = "- Sections with marked damage regions: {sections}."
NOTED = (
    "- The user noted damage on these sections (damage_note in status; no "
    "regions are marked from it): {sections}."
)

POSITIONS_GIVEN = "- The positions shown are given; this run does not change them."
TRANSFORMS_GIVEN = (
    "- Existing linear transforms are supplied and fixed for this run, orientation included."
)
ORIENTATION_GIVEN = "- The orientation shown is fixed; transforms are not part of this run."
CANVAS = (
    "- Sections are drawn at their true physical size, from their pixel "
    "size; a scale of 1.0 keeps it."
)
FRAME = (
    "- In-plane transforms: x runs right and y down, shifts are millimetres, "
    "and rotation and scale act about the picture's centre."
)
TRANSFORM_CAP = "- Each transform tool call takes at most {cap} {sections}."
HEMISPHERE_CUE = "- What marks a hemisphere, from the user: {cue}"
USER_FACT = "- {fact}"

CHANNELS_SHARED = "- Raw channels of every section's file: {names}."
CHANNELS_PER_SECTION = "- Raw channels of each section's file: {names}."


def section_images(on: ToolsOn, opening: str) -> str:
    """The fact on the section images, with *opening* saying how
    ``preprocessed`` was made."""
    made = on.say("make_image", " and those made with make_image")
    return (
        f"- Section images: the raw channels{made}. `preprocessed`, the "
        f"default, was made when the job opened: {opening}. A fit reads "
        "exactly the image a picture of it shows."
    )


def cell_facts(channels: Sequence[CellChannel], on: ToolsOn) -> list[str]:
    """Return the facts on the user's cell maps: each channel and its marker, how an
    image is made from them, how a fit reads it and why counting a channel a fit read
    is circular.

    Parameters
    ----------
    channels
        The job's cell channels (``inputs.cells``).
    on
        What the job switches off and the run lacks.

    Returns
    -------
    list of str
        One bullet; none without cell maps.
    """
    if not channels:
        return []
    named = "; ".join(
        f"`{channel.name}`" + (f" ({channel.marker})" if channel.marker else "")
        for channel in channels
    )
    made = on.say(
        "make_image",
        " Nothing is drawn from them until you make an image: make_image with cells "
        "({channel: weight}) and cell_kernel_um draws their density as a section image "
        "you name, for a section with a cell table and no useful stain, or a marker used "
        f"as an anatomical landmark.{cell_fit_words(on)}",
    )
    counted = on.say(
        "export_maps",
        " export_maps writes every channel's cells with their atlas region (cells_ccf.csv) "
        "and marks the channels a fit of that section read: counting the cells that pulled "
        "the borders onto themselves is circular.",
        " Counting the cells a fit read is circular: the fit pulled the borders onto them.",
    )
    return [
        f"- Cell maps from the user (segmented cells, by channel): {named}. A channel's "
        "density shows where cells are dense whatever the stain; a marker's density "
        f"outlines the region its cells fill, and only that region.{made}{counted}"
    ]


ATLAS_IMAGES = "- Atlas images: {images}."
DEFAULT_NISSL = " The fits' default `{nissl}` is `{image}` on this atlas."
ATLAS_DESCRIBED = "- The atlas as BrainGlobe describes it: {description}"
PICTURE_SIZE = (
    "- Picture size is yours to choose: `resolution`, {low} to {high} pixels on the long edge."
)
BORROWED = (
    "- `{borrowed}`: the Nissl template of {atlas} (the Blue Brain averaged "
    "Nissl, registered to the CCFv3 annotation), resampled onto this atlas's "
    "grid."
)
FIREANTS_NOT_INSTALLED = (
    "- FireANTs (or torch) is not installed on this host, so fireants_syn cannot run."
)


def run_facts(
    spec: JobSpec,
    state: Stack,
    *,
    position_range: tuple[float, float],
    axis_ends: tuple[str, str],
) -> list[str]:
    """Return the facts about the stack, the atlas and what the run changes.

    Parameters
    ----------
    spec
        The job's settings.
    state
        The stack as the run starts.
    position_range
        The lowest and highest atlas position, in millimetres.
    axis_ends
        What the low and the high end of the slicing axis are in this
        atlas (``core.space.slice_axis_ends``).

    Returns
    -------
    list of str
        One bullet per fact.
    """
    low, high = position_range
    axis = PLANE_AXIS_LABEL.get(state.plane, "AP")
    facts = [
        RANGE.format(axis=axis, low=low, high=high, low_end=axis_ends[0], high_end=axis_ends[1]),
        _interval_fact(state),
        _angles_fact(state, spec.tools_on, supplied=bool(spec.inputs.get("angles"))),
        *_section_facts(spec, state),
        *_change_facts(spec),
    ]
    if spec.has("transform"):
        facts += _transform_facts(spec)
    facts += [USER_FACT.format(fact=fact.strip()) for fact in spec.facts if fact.strip()]
    return facts


def _interval_fact(state: Stack) -> str:
    if state.interval_mm is None:
        return NO_INTERVAL
    thickness = "" if state.thickness_mm is None else THICKNESS.format(state.thickness_mm)
    return INTERVAL.format(interval=state.interval_mm, thickness=thickness)


def _angles_fact(state: Stack, on: ToolsOn, *, supplied: bool) -> str:
    """The statement's line on the cutting angles: supplied ones as a fact,
    the job's own setting as a starting point."""
    if state.mixed_angles:
        return mixed_angles(on)
    pitch, yaw = state.stack_angles
    words = STACK_ANGLES if supplied else STARTING_ANGLES
    return words.format(pitch=pitch, yaw=yaw)


def _section_facts(spec: JobSpec, state: Stack) -> list[str]:
    ordered = state.in_order()
    initial = [s for s in ordered if s.position_source == INITIAL]
    facts = [SET_POSITIONS]
    if len(initial) == len(ordered):
        facts = [ALL_INITIAL]
    elif initial:
        facts = [INITIAL_POSITIONS.format(initial=len(initial), count=len(ordered))]
    damaged = [s.id for s in ordered if s.damaged]
    if damaged:
        facts.append(DAMAGED.format(sections=", ".join(damaged)))
    notes = cast("Mapping[str, str]", spec.inputs.get("damaged") or {})
    noted = [s.id for s in ordered if s.id in notes]
    if noted:
        facts.append(NOTED.format(sections=", ".join(noted)))
    frozen = freeze.statement(spec.frozen, [s.id for s in ordered])
    if frozen:
        facts.append(frozen)
    return facts


def _change_facts(spec: JobSpec) -> list[str]:
    frozen_everywhere = freeze.everywhere(spec.frozen)
    facts = [POSITIONS_GIVEN]
    if spec.has("position") and "position" not in frozen_everywhere:
        facts = []
    if spec.has("transform"):
        return facts
    if spec.has("nonlinear"):
        return [*facts, TRANSFORMS_GIVEN]
    return [*facts, ORIENTATION_GIVEN]


def _transform_facts(spec: JobSpec) -> list[str]:
    frozen_everywhere = freeze.everywhere(spec.frozen)
    mirrors = not spec.off("interactive_transform") and "orientation" not in frozen_everywhere
    facts: list[str] = [CANVAS, FRAME]
    cap = spec.transform.max_parallel
    if cap < MAX_PARALLEL_TRANSFORMS:
        sections = "section" if cap == 1 else "sections"
        facts.append(TRANSFORM_CAP.format(cap=cap, sections=sections))
    cue = spec.transform.hemisphere_cue.strip()
    if cue and mirrors:
        facts.append(HEMISPHERE_CUE.format(cue=cue))
    return facts


def channel_facts(
    spec: JobSpec,
    channels: Channels | None,
    atlas_channels: tuple[str, ...] | None,
    *,
    max_resolution: int | None,
    nissl_image: str | None,
    on: ToolsOn,
) -> list[str]:
    """Return the facts on what the pictures and fits read.

    Parameters
    ----------
    spec
        The job's settings, which say how ``preprocessed`` was made.
    channels
        The raw channel names (:func:`section_channels`).
    atlas_channels
        The atlas's images and ``borders``.
    max_resolution
        The largest ``look`` picture where the agent sizes pictures; None
        where it does not.
    nissl_image
        What the fits' default ``nissl`` image is on this atlas.
    on
        What the job switches off and the run lacks.

    Returns
    -------
    list of str
        The raw channels, the section images, the user's cell maps, the atlas
        images and the picture size, one bullet each.
    """
    facts: list[str] = []
    if isinstance(channels, list) and channels:
        names = ", ".join(channels)
        facts.append(CHANNELS_SHARED.format(names=names))
    elif isinstance(channels, dict) and channels:
        names = "; ".join(f"{name}: {', '.join(listed)}" for name, listed in channels.items())
        facts.append(CHANNELS_PER_SECTION.format(names=names))

    settings = spec.image_settings()
    opening = opening_words(opening_source(settings))
    if opening:
        facts.append(section_images(on, opening))
    facts += cell_facts(settings.cell_channels, on)
    images = [name for name in atlas_channels or () if name not in (BORDERS, NISSL)]
    if images:
        line = ATLAS_IMAGES.format(images=", ".join(images))
        if nissl_image:
            line += DEFAULT_NISSL.format(nissl=NISSL, image=nissl_image)
        facts.append(line)
    if max_resolution:
        size = PICTURE_SIZE.format(low=MIN_RESOLUTION, high=max_resolution)
        facts.append(size)
    return facts


def atlas_facts(atlas_name: str, atlas_channels: tuple[str, ...] | None) -> list[str]:
    """Return what the atlas and its borrowed Nissl image are.

    Parameters
    ----------
    atlas_name
        The BrainGlobe atlas.
    atlas_channels
        The atlas's images and ``borders``.

    Returns
    -------
    list of str
        BrainGlobe's own description of the atlas
        (:mod:`langslice.core.atlas.details`) and, where the atlas is offered
        it, what the borrowed Nissl is.
    """
    facts: list[str] = []
    described = atlas_description(atlas_name)
    if described:
        facts.append(ATLAS_DESCRIBED.format(description=described))
    if atlas_channels and BORROWED_NISSL in atlas_channels:
        facts.append(BORROWED.format(borrowed=BORROWED_NISSL, atlas=AUGMENTED_ATLAS))
    return facts


def engine_fact(tool_names: Collection[str]) -> str | None:
    """Return the line said when the deformable engine cannot run here.

    Parameters
    ----------
    tool_names
        The run's tools.

    Returns
    -------
    str or None
        The line naming the tools that need FireANTs; None when it runs, or
        when no tool of the run needs it.
    """
    if "fireants_syn" not in tool_names or engine_available():
        return None
    return FIREANTS_NOT_INSTALLED


def section_channels(workspace: Workspace, state: Stack) -> Channels | None:
    """Return the raw channel names of the stack's sections.

    Parameters
    ----------
    workspace
        The run's workspace, which reads the section files.
    state
        The stack whose sections' files are read.

    Returns
    -------
    list of str, dict of str to list of str, or None
        One list when every section shares it, else each section's by
        filename; None when no file reads.
    """
    named: dict[str, list[str]] = {}
    for section in state.in_order():
        names = _channel_names(workspace, section.id)
        if names is not None:
            named[section.id] = names
    distinct = {tuple(names) for names in named.values()}
    if len(distinct) == 1:
        return list(next(iter(distinct))) or None
    return named or None


def _channel_names(workspace: Workspace, section_id: str) -> list[str] | None:
    try:
        return list(workspace.section_channels(section_id)[0])
    except IMAGE_FAILURES:
        return None
