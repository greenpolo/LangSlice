"""The job statement every door gives a registration agent, in one place.

The statement frames the work and reports what the agent cannot see for
itself. It says what a good registration is and how it is judged
(:data:`GOAL`), the few working principles that hold for every run ("How to
work:"), the facts of this run that no tool call shows sooner, and the rules
``submit`` enforces. Each tool is described once, by its own description
(:mod:`~langslice.tools.descriptions.render`): the statement neither lists
nor describes the tools. ``position.playbook`` adds a step-by-step
positioning method for models that do not find one on their own. It names
no atlas region and no absolute position, only kinds of structure as
examples: the same text runs against every BrainGlobe atlas, species and
plane.

:data:`STATEMENT` is the whole statement with its slots, its run facts from
:mod:`~langslice.tools.descriptions.run_facts`. Every door says the same
statement (:func:`job_statement`) and adds only what it must say
differently (:mod:`~langslice.tools.descriptions.door_text`): the ADK agent
the user's notes, with the opening pictures and the status table as parts
of their own; MCP the ``show_stack`` pages to read and the user's notes
(also the prompt ``langslice job FOLDER launch`` prints).

The ADK agent's system prompt is :data:`SYSTEM_PROMPT`, the same for every
job. A line that names a tool is built for the tools the job has on
(:class:`~langslice.job.settings.tools_on.ToolsOn`); the user's own words are
never changed.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import cast

from langslice.core.atlas.images import default_image
from langslice.core.pictures.opening import DEFAULT_IMAGE_LIMIT
from langslice.core.pictures.options import available_atlas_channels
from langslice.core.pictures.sizes import AUTO_RESOLUTION
from langslice.core.stack.section import INITIAL
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.job.gates import (
    STRICT_INTERVAL_TOLERANCE,
)
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.descriptions.description import AGENT_DOOR
from langslice.tools.descriptions.door_text import (
    status_and_notes,
    user_notes_lines,
)
from langslice.tools.descriptions.run_facts import (
    Channels,
    atlas_facts,
    channel_facts,
    run_facts,
    section_channels,
)

SYSTEM_PROMPT = (
    "You are an expert neuroanatomist registering one brain with LangSlice: "
    "a stack of histology sections from one brain, placed in a BrainGlobe "
    "atlas. The first message gives the job: what to do, the tools, and the "
    "facts about this stack and atlas. Work the job with the tools and "
    "finish with `submit`."
)

STATEMENT = """\
You are an expert neuroanatomist registering {count} {plane} histology \
sections of one brain to the {atlas} atlas ({species}).

{goal}

Your job: {job}.{task_notes}

How to work:
{method}

Run facts:
{facts}

Constraints:
{constraints}"""

BRAINS_STATEMENT = """\
You are an expert neuroanatomist registering {count} brains, each a stack of \
histology sections cut from one brain, to their BrainGlobe atlases: {names}.

{goal}

Your job, for each brain: {job}.{task_notes}

How to work:
{method}

Run facts of every brain:
{facts}

Constraints on every brain:
{constraints}"""

BRAIN_FACTS = """\
Brain {name}: {count} {plane} sections, to the {atlas} atlas ({species}).{own}"""

GOAL = (
    "The goal is that every visible structure of each section lies on its "
    "region in the atlas: the section's outline on the atlas outline, and "
    "every distinct internal structure (cell layers, fibre tracts, ventricles, "
    "dense nuclei) on its own atlas region. A person will judge your work by "
    "exactly that, looking at the atlas borders drawn over each section."
)

JOB_POSITIONS_AND_ANGLES = (
    "place each section along the slicing axis and give the sections their cutting "
    "angles (one plane for the stack, or one per block where the brain was cut in parts)"
)
JOB_TRANSFORM_AND_ORIENTATION = (
    "align each section in plane, turning or mirroring any section that is {turned}"
)
MIRRORED_OR_TURNED = "turned or mirrored"
JOB_EVERY_DEFORMATION = "warp every section onto the atlas on top of its linear alignment"
JOB_SOME_DEFORMATIONS = "warp a section onto the atlas where that improves on its linear alignment"
JOB_REVIEW = "review the stack"

TASK_NOTE_TITLES: dict[str, str] = {
    "position": "Positioning",
    "transform": "In-plane alignment",
    "nonlinear": "Nonlinear deformation",
}
TASK_NOTES = "{title} notes from the user:"

SUBMIT_POSITIONS = "- `submit` is refused while any section is still at its starting position."
STRICT_SPACING = (
    "- Every consecutive spacing must be within {tolerance:.0%} of "
    "{interval:.3f} mm, and no interval break may be reported."
)
SUBMIT_TRANSFORMS = "- `submit` is refused unless every section carries a transform."
SUBMIT_DEFORMATIONS = (
    "- `submit` is refused unless every section carries a deformation at its current placement."
)
NO_LIMITS = (
    "- There is no limit on time, tokens or tool calls: only the quality of "
    "the registration counts."
)


def look(on: ToolsOn) -> str:
    """The first working principle: looking is the test, for the tools *on* has."""
    zoom = on.say("zoom", " and zoom on the internal structures")
    return (
        "- Looking is the only test of correctness: at the section, at the "
        "atlas, and above all at the atlas borders drawn over the section. "
        f"Look often{zoom}. Judge every change by its picture, never by a "
        "fit's numbers: overlap and similarity scores such as Dice, IoU or "
        "image correlation can rate a wrong registration as good (Rohlfing "
        "2012, IEEE Transactions on Medical Imaging 31:153), so experts judge "
        "a registration by its overlay. Judge every distinct internal structure, "
        "at a size where its border shows, not only the outline or the one "
        "structure you know best: in one run a wrong cutting angle hid behind "
        "the structure that fitted."
    )


WRONG_PLANE = (
    "- If the section shows a distinct structure that the atlas at its place "
    "does not (or vice versa), the section's position or cutting angle is wrong."
)
BEFORE_FITTING = (
    " Fix that before fitting further: a fit refines a placement that is "
    "already close and cannot repair a wrong plane."
)
READ_BY_EYE = (
    "- Read the depths by eye: you know which structure belongs at which "
    "depth, and a search's score does not. A score compares whole pictures, "
    "so tissue a section lost, a stain unlike the atlas image, or a section "
    "turned or cut at an angle pulls it: in past runs its best depths sat "
    "half a millimetre or more from the anatomy on several brains. "
    "Structures that appear, disappear or change shape within a few sections "
    "(a commissure crossing the midline, a ventricle opening, the first "
    "section of a nucleus) pin a key section's depth in seconds, drawn "
    "against the atlas at a handful of candidate depths. Set key sections "
    "along the whole stack, the middle as well as the ends, and place the "
    "rest between them by section number. In one run a line through five "
    "key sections left the middle of a stack 0.6 mm off and the summary "
    "called that middle good: more key sections, and each section's overlay "
    "held against the line, would have shown it."
)
EVEN_SERIES = (
    "- An evenly cut series falls near one line of depth against section "
    "number: a step about twice its neighbours' has marked a missing section, "
    "and the ends and the hardest-to-read sections are where lines went "
    "wrong. A section whose anatomy disagrees with the line is a key section "
    "of its own."
)
ANGLES_BY_EYE = (
    "- The cutting angles show in the anatomy too. A tilted section meets "
    "different depths in different parts, so the depth one part of a section "
    "matches against the depth a far part matches gives the tilt: top "
    "against bottom or front against back for pitch, left against right for "
    "yaw. Decide between angles by their pictures: a search's scores have "
    "barely differed across several degrees. With one hemisphere in view, "
    "yaw trades against depth and is poorly set."
)
TURNED = (
    "- A turned or mirrored section looks more like its neighbours than like "
    "the atlas: set beside a neighbour that is already right, its orientation "
    "shows. In one run, registering each section to its neighbours fixed the "
    "orientations a search over every orientation had half wrong. A mirrored "
    "section fits at the stack's yaw with the sign reversed."
)
PLANE_FIRST = (
    "- Care spent on positions and cutting angles first pays off: changing "
    "either later clears the section's deformation and leaves its in-plane "
    "transform fitted to the old plane."
)
DAMAGE = (
    "- A section that lost tissue (a hemisphere gone, cortex torn away, the "
    "olfactory bulbs cut off) still has the whole atlas drawn on it, and "
    "every fit compares the two: the missing part pulls an affine to shrink "
    "the atlas onto what is left, and pulls the surviving tissue into the "
    "gap. Marking the lost regions with `mark_damage` takes them out of every "
    "fit of that section, so the tissue that survives drives it. In past "
    "tests a large loss marked before the first fit kept the affine honest, "
    "while marking it afterwards did not undo an affine already pulled; a "
    "coarse mark (a whole region on one side) did as well as the lost "
    "subregions; small losses (a frayed edge, a nick) moved no fit; and "
    "marking a region that is mostly there made the fit worse, since its "
    "tissue left the comparison. A piece that moved but is intact, a tear or "
    "a hole is not a loss: marking it throws away tissue that can still be "
    "placed."
)
LANDMARKS = (
    "- A whole-section fit can leave a local error: one structure beside its "
    "outline, or tissue shifted a little off its place. "
    "`set_landmarks` pairs points on the section with their places on the "
    "atlas, with anchors (pairs whose two ends are one point) on the tissue "
    "around that should stay; `landmark_triangulation` then moves the tissue "
    "inside the anchors and leaves the rest, one section at a time. In past "
    "runs whole-section warps, B-splines included, left drooping flaps of "
    "tissue where they were; ten to twenty pairs with anchors moved them "
    "without folds."
)
CHECK_EVERY_OVERLAY = (
    "- Before you submit a brain, look at every section's overlay at a size "
    "where its internal borders show, and say in your summary which sections "
    "still sit off their regions, and where. The person reads the summary "
    "to decide which sections to trust: a stack called good where it is off "
    "sends them to the wrong sections."
)
NARRATE = (
    "- Before each step, write one short plain sentence on what you are about "
    "to do, to which sections and why, without tool names or arguments; for "
    "example: \"I'm moving the hindbrain sections 0.2 mm back because their "
    'fourth ventricle matches the atlas further back." A scientist who does '
    "not know the tools follows the run by these sentences."
)


def playbook(on: ToolsOn) -> list[str]:
    """The step-by-step positioning method, for the tools *on* has."""
    views = on.listed([("look", "section or atlas views"), ("zoom", "`zoom`")])
    return [
        "- Start from the opening stack and identify anatomical progression, "
        "possible interleaved series, missing sections and uncertain "
        "orientations. Form initial position hypotheses from the anatomy.",
        "- Use `look` in mode positioning to compare sections "
        "with candidate atlas positions and their neighbours. "
        f"Use {views} when you need more detail.",
        "- Write supported placements (`section.placed_at` through `job.write`), in groups that "
        "you can assess together. Revisit uncertain sections as their neighbours "
        "become clearer; the nominal interval informs the search but does not "
        "replace anatomical evidence.",
        "- Review the whole stack in positioning mode after "
        "changes. Check both sides of an apparent gap before reporting an "
        "interval break. Complete the enabled alignment and deformation tasks "
        "before submitting.",
    ]


@dataclass(frozen=True)
class StatementFacts:
    """What the job statement reports of one run."""

    spec: JobSpec
    state: Stack
    tool_names: tuple[str, ...]
    species: str
    position_range: tuple[float, float]
    axis_ends: tuple[str, str]
    channels: Channels | None
    atlas_channels: tuple[str, ...]
    nissl_image: str
    max_resolution: int | None

    @classmethod
    def from_run(
        cls,
        spec: JobSpec,
        state: Stack,
        workspace: Workspace,
        *,
        tool_names: Sequence[str],
        max_resolution: int | None = None,
        auto: bool | None = None,
    ) -> StatementFacts:
        """Return the facts of a run of ``spec`` on ``state``.

        Parameters
        ----------
        spec
            The job's settings.
        state
            The stack as the run starts.
        workspace
            The run's workspace: the atlas and the section files.
        tool_names
            The tools the run has.
        max_resolution
            The largest picture the driver model takes; None: the OpenAI
            lanes' (``core.pictures.opening.DEFAULT_IMAGE_LIMIT``).
        auto
            Whether the caller sizes each picture; None: the spec's image
            resolution is ``"auto"``.

        Returns
        -------
        StatementFacts
            What the statement reports.
        """
        if auto is None:
            auto = spec.image_resolution == AUTO_RESOLUTION
        if not auto:
            max_resolution = None
        elif max_resolution is None:
            max_resolution = DEFAULT_IMAGE_LIMIT[0]
        atlas = cast("object", workspace.atlas)
        return cls(
            spec=spec,
            state=state,
            tool_names=tuple(tool_names),
            species=workspace.species,
            position_range=workspace.position_range,
            axis_ends=workspace.axis_ends,
            channels=section_channels(workspace, state),
            atlas_channels=available_atlas_channels(workspace),
            nissl_image=default_image(atlas),
            max_resolution=max_resolution,
        )


def job_statement(
    facts: StatementFacts,
    *,
    door: str,
    opening: Sequence[str] = (),
    notes: str = "",
    review: Sequence[str] = (),
) -> str:
    """Return what ``door`` tells the agent of the job (see the module text).

    Parameters
    ----------
    facts
        The run the statement reports.
    door
        ``agent``, ``mcp`` or ``cli``.
    opening
        The door's own paragraphs: MCP's on its opening pictures
        (:func:`opening_for_mcp`) and on scripts, the ADK agent's on its
        ``python`` tool.
    notes
        The user's notes for the job (:func:`read_notes`).
    review
        The line on the review comments still open
        (:func:`review_lines`; none without).

    Returns
    -------
    str
        The whole text.
    """
    lines = [build_job_statement(facts)]
    if door == AGENT_DOOR:
        paragraphs = [line for text in opening for line in ("", text)]
        return "\n".join([*lines, *paragraphs, *user_notes_lines(notes), *review])

    if opening:
        lines += ["", *opening]
    lines += user_notes_lines(notes)
    lines += review
    if not _untouched(facts.state):
        lines += ["", status_and_notes(facts.state)]
    return "\n".join(lines)


def _untouched(state: Stack) -> bool:
    """Return whether no section has been placed, aligned or marked yet and no
    run notes were added: the status table would only repeat placeholder
    positions then."""
    return all(note.startswith("ingest:") for note in state.notes) and all(
        section.position_source == INITIAL
        and section.transform is None
        and section.deformation is None
        and not section.damaged_regions
        for section in state.in_order()
    )


def build_job_statement(facts: StatementFacts) -> str:
    """Return the job statement of a run: :data:`STATEMENT`, filled.

    Parameters
    ----------
    facts
        The run the statement reports.

    Returns
    -------
    str
        The statement, the same for every door.
    """
    spec, state, names = facts.spec, facts.state, facts.tool_names
    shown, constraints = _facts_and_constraints(facts)
    return STATEMENT.format(
        count=len(state.slices),
        plane=state.plane,
        atlas=state.atlas,
        species=facts.species,
        goal=GOAL,
        job="; ".join(_job(spec)) or JOB_REVIEW,
        task_notes=_block(task_notes(spec)),
        method="\n".join(_method(spec, names)),
        facts="\n".join(shown),
        constraints="\n".join(constraints),
    )


def brains_statement(brains: Sequence[tuple[str, StatementFacts]]) -> str:
    """Return the statement of a run over several brains: what to do and how,
    and the facts and constraints every brain shares, once
    (:data:`BRAINS_STATEMENT`, from the first brain's settings: a project asks
    every brain for the same steps), then each brain's own (:data:`BRAIN_FACTS`).

    Parameters
    ----------
    brains
        Each brain's name and the facts of its run, in order.

    Returns
    -------
    str
        The statement.
    """
    first = brains[0][1]
    each = [_facts_and_constraints(facts) for _name, facts in brains]
    shared_facts = [line for line in each[0][0] if all(line in held for held, _c in each)]
    shared_rules = [line for line in each[0][1] if all(line in held for _f, held in each)]
    parts = [
        BRAINS_STATEMENT.format(
            count=len(brains),
            names=", ".join(name for name, _facts in brains),
            goal=GOAL,
            job="; ".join(_job(first.spec)) or JOB_REVIEW,
            task_notes=_block(task_notes(first.spec)),
            method="\n".join(_method(first.spec, first.tool_names)),
            facts="\n".join(shared_facts),
            constraints="\n".join(shared_rules),
        )
    ]
    for (name, facts), (shown, rules) in zip(brains, each, strict=True):
        own = [line for line in shown if line not in shared_facts]
        own += [line for line in rules if line not in shared_rules]
        parts.append(
            BRAIN_FACTS.format(
                name=name,
                count=len(facts.state.slices),
                plane=facts.state.plane,
                atlas=facts.state.atlas,
                species=facts.species,
                own=_block(own),
            )
        )
    return "\n\n".join(parts)


def _facts_and_constraints(facts: StatementFacts) -> tuple[list[str], list[str]]:
    """The run facts and the constraints of one brain's run."""
    spec, state, names = facts.spec, facts.state, facts.tool_names
    named_in_facts = ("make_image", "export_maps")
    absent = [name for name in named_in_facts if name not in names]
    shown = [
        *run_facts(
            spec,
            state,
            position_range=facts.position_range,
            axis_ends=facts.axis_ends,
        ),
        *channel_facts(
            spec,
            facts.channels,
            facts.atlas_channels,
            max_resolution=facts.max_resolution,
            nissl_image=facts.nissl_image,
            on=ToolsOn(spec.tools_on.off | frozenset(absent)),
        ),
        *atlas_facts(state.atlas, facts.atlas_channels),
    ]
    constraints = [
        *_position_constraints(spec, state),
        *_transform_constraints(spec),
        *_deformation_constraints(spec),
        NO_LIMITS,
    ]
    return shown, constraints


def _writes_positions(spec: JobSpec) -> bool:
    """Return whether placing the sections is asked."""
    return spec.has("position")


def positions_on(spec: JobSpec) -> bool:
    """Whether positions or cutting angles are asked: the Positioning task, or the
    stack's cutting angles left to the agent (``transform.angles``)."""
    return bool(spec.has("position") or (spec.has("transform") and spec.transform.angles))


def _job(spec: JobSpec) -> list[str]:
    jobs: list[str] = []
    if _writes_positions(spec):
        jobs.append(JOB_POSITIONS_AND_ANGLES)
    if spec.has("transform"):
        jobs.append(_transform_job(spec))
    if spec.has("nonlinear"):
        deformation = JOB_SOME_DEFORMATIONS
        if spec.nonlinear.require_deformation:
            deformation = JOB_EVERY_DEFORMATION
        jobs.append(deformation)
    return jobs


def _transform_job(_spec: JobSpec) -> str:
    return JOB_TRANSFORM_AND_ORIENTATION.format(turned=MIRRORED_OR_TURNED)


def _position_constraints(spec: JobSpec, state: Stack) -> list[str]:
    if not _writes_positions(spec):
        return []
    if not spec.position.strict_interval:
        return [SUBMIT_POSITIONS]
    interval = state.interval_mm
    spacing = STRICT_SPACING.format(tolerance=STRICT_INTERVAL_TOLERANCE, interval=interval)
    return [SUBMIT_POSITIONS, spacing]


def _transform_constraints(spec: JobSpec) -> list[str]:
    if not spec.has("transform"):
        return []
    return [SUBMIT_TRANSFORMS]


def _deformation_constraints(spec: JobSpec) -> list[str]:
    if spec.has("nonlinear") and spec.nonlinear.require_deformation:
        return [SUBMIT_DEFORMATIONS]
    return []


def _method(spec: JobSpec, names: Collection[str]) -> list[str]:
    method = [look(spec.tools_on)]
    fits = spec.has("transform") or spec.has("nonlinear")
    if positions_on(spec):
        method.append(WRONG_PLANE + (BEFORE_FITTING if fits else ""))
    if _writes_positions(spec):
        method += [READ_BY_EYE, EVEN_SERIES]
    if spec.has("position"):
        method.append(ANGLES_BY_EYE)
    if spec.has("transform"):
        method.append(TURNED)
    if positions_on(spec) and fits:
        method.append(PLANE_FIRST)
    if _writes_positions(spec) and spec.position.playbook:
        method += playbook(spec.tools_on)
    if "mark_damage" in names:
        method.append(DAMAGE)
    if {"set_landmarks", "landmark_triangulation"} <= set(names):
        method.append(LANDMARKS)
    method += [CHECK_EVERY_OVERLAY, NARRATE]
    return method


def _block(lines: Sequence[str]) -> str:
    """Return ``lines`` each after a line break: a block that follows text."""
    return "".join(f"\n{line}" for line in lines)


def task_notes(spec: JobSpec) -> list[str]:
    """Return the user's notes for each task that is on, under its name.

    Parameters
    ----------
    spec
        The job's settings, which hold each task's ``notes``.

    Returns
    -------
    list of str
        Per task with a note, a blank line, its heading and one ``- `` line
        per non-empty line of the note, verbatim.
    """
    notes = {
        "position": spec.position.notes,
        "transform": spec.transform.notes,
        "nonlinear": spec.nonlinear.notes,
    }
    lines: list[str] = []
    for task, title in TASK_NOTE_TITLES.items():
        if not spec.has(task):
            continue
        body = [line.strip() for line in notes[task].splitlines() if line.strip()]
        if body:
            lines += ["", TASK_NOTES.format(title=title)]
            lines += [f"- {line}" for line in body]
    return lines
