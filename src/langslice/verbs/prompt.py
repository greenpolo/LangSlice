"""The launch prompt of a registering agent, and the reviewers' prompts.

The prompt is the role line, the job statement (what a good registration is, how to work, the
run facts no tool call shows sooner), each brain's opening, notes, open review comments and
status, the MCP tools, the paragraph on scripts and the person's instructions. Each tool is
described once, by its own description: the prompt neither lists nor describes the tools. It
names no atlas region and no absolute position, so the same text runs against every BrainGlobe
atlas, species and plane. The user's own words are never changed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from langslice.core.atlas.images import AUGMENTED_ATLAS, BORROWED_NISSL, NISSL, default_image
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.options import BORDERS, available_atlas_channels
from langslice.core.pictures.sizes import MIN_RESOLUTION
from langslice.core.sections.cells import CellChannel
from langslice.core.stack.section import INITIAL
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import status_text
from langslice.core.workspace import Workspace
from langslice.job.folder.layout import JobLayout
from langslice.job.review import read_comments, revised
from langslice.job.settings.spec import JobSpec

Channels = list[str] | dict[str, list[str]]

STATEMENT = """\
{opening}

{goal}

Your job{each}: {job}.

How to work:
{method}

Run facts{of_every}:
{facts}"""

ONE_BRAIN = (
    "You are an expert neuroanatomist registering {count} {plane} histology "
    "sections of one brain to the {atlas} atlas ({species})."
)
SEVERAL_BRAINS = (
    "You are an expert neuroanatomist registering {count} brains, each a stack of "
    "histology sections cut from one brain, to their BrainGlobe atlases: {names}."
)
FOR_EACH_BRAIN = ", for each brain"
OF_EVERY_BRAIN = " of every brain"
BRAIN_FACTS = "Brain {name}: {count} {plane} sections, to the {atlas} atlas ({species}).{own}"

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
    "align each section in plane, turning or mirroring any section that is turned or mirrored"
)
JOB_SOME_DEFORMATIONS = "warp a section onto the atlas where that improves on its linear alignment"
JOB_REVIEW = "review the stack"

LOOK = (
    "- Judge a registration by eye, as people do: by how well visibly distinct internal "
    "structures line up with their atlas borders. Zoom in on those structures and align "
    "them. A fit's numbers can rate a wrong registration as good: overlap and similarity "
    "scores such as Dice, IoU or image correlation are poor stand-ins for accuracy (Rohlfing "
    "2012, IEEE Transactions on Medical Imaging 31:153)."
)
ENOUGH = (
    "- Stop refining a section once its visible structures lie on their atlas regions: a change "
    "the pictures do not show is not worth its time."
)
WRONG_PLANE = (
    "- A distinct structure that the section shows and the atlas at its place does not (or the "
    "reverse) means its position or cutting angle is wrong."
)
BEFORE_FITTING = (
    " Fix that before fitting: a fit cannot repair a wrong plane, and changing the plane later "
    "clears the section's deformation."
)
READ_BY_EYE = (
    "- Read depths by eye. A search scores how much a section looks like the atlas image, so it "
    "places only sections imaged like that image: on two-photon sections against Allen's "
    "two-photon template, 86 to 97% of sections scored best within 300 um of their true depth. "
    "On stained sections placed by curators (DAB, DAPI) 9 to 79% did, a whole search shifted the "
    "stack by up to 0.3 mm, and reading by eye placed sections as well (December 2026 tests). "
    "You know which structure belongs at which depth. Structures that appear, vanish or change "
    "shape within a few sections pin key sections; set them along the whole stack, the middle "
    "as well as the ends, and place the rest by section number: an evenly cut series falls "
    "near one line, a step about twice its neighbours' marks a missing section, and a section "
    "whose anatomy disagrees with the line is a key section of its own. In our experience the "
    "ends and the hardest-to-read sections are where a line goes wrong."
)
ANGLES_BY_EYE = (
    "- Read the cutting angles from the anatomy too: a tilted section meets different depths "
    "in different parts (top against bottom for pitch, left against right for yaw). On stained "
    "sections a 3-degree tilt changed a search's score an eighth as much as on two-photon "
    "sections, and some scored the tilt better than the true angles (December 2026 tests), so "
    "choose angles by their pictures and keep no searched angle the pictures do not show. With "
    "one hemisphere in view, yaw trades against depth."
)
TURNED = (
    "- A turned or mirrored section looks more like its neighbours than like the atlas: set "
    "it beside a neighbour already right; comparing with neighbours is more reliable than a "
    "search over every orientation. A mirrored section fits at the stack's yaw with the sign "
    "reversed."
)
DAMAGE = (
    "- Registration matches images, so the atlas a fit compares should look like the section. "
    "A section that lost a large part (a hemisphere, torn-away cortex) still has the whole "
    "atlas drawn on it, and the missing part pulls fits and searches: an affine shrinks the "
    "atlas onto what is left and pulls the surviving tissue into the gap. `mark_damage` the "
    "lost regions before the first fit, since marking later does not undo a pulled fit; every "
    "fit made after marking leaves them out, and a fit of your own takes "
    "`langslice.damage_mask(section)`. "
    "Generally a coarse mark (a whole region on one side) does as well as the lost "
    "subregions, small losses (a frayed edge, a nick) move no fit, and marking a region that "
    "is mostly there makes the fit worse. A moved but intact piece, a tear or a hole is not a "
    "loss: marking it throws away tissue that can still be placed."
)
LANDMARKS = (
    "- A warp can leave one structure beside its outline, or a flap of tissue drooping. "
    "`set_landmarks` with anchors (pairs whose two ends are one point) on the tissue around "
    "it, then `landmark_triangulation`, moves that tissue and leaves the rest, "
    "often where whole-section warps, B-splines included, cannot."
)
PIECES = (
    "- A piece of tissue that came off whole (a cut-off cerebellum, a drifted hippocampus) can "
    "be fitted on its own against its own regions and joined back with "
    "`section.pieces_deformation` (the job folder's AGENTS.md ends with the example)."
)
NARRATE = (
    "- Before each step, write one plain sentence on what you are about to do, to which "
    "sections and why, without tool names: a scientist who does not know the tools follows "
    "the run by these sentences."
)

PRINCIPLES: tuple[tuple[str, Callable[[JobSpec], bool]], ...] = (
    (LOOK, lambda spec: True),
    (ENOUGH, lambda spec: True),
    (WRONG_PLANE, lambda spec: spec.has("position") and not _fits(spec)),
    (WRONG_PLANE + BEFORE_FITTING, lambda spec: spec.has("position") and _fits(spec)),
    (READ_BY_EYE, lambda spec: spec.has("position")),
    (ANGLES_BY_EYE, lambda spec: spec.has("position")),
    (TURNED, lambda spec: spec.has("transform")),
    (DAMAGE, lambda spec: True),
    (LANDMARKS, lambda spec: True),
    (PIECES, lambda spec: spec.has("nonlinear")),
    (NARRATE, lambda spec: True),
)
"""The working principles, each with when it stands."""

PLANE_AXIS_LABEL = {"coronal": "AP", "sagittal": "ML", "horizontal": "DV"}
RANGE = (
    "- Positions are {axis} millimetres along the slicing axis, {low:.2f} to "
    "{high:.2f}: {low:.2f} is the {low_end} edge of the atlas, and positions "
    "increase toward {high_end}."
)
INTERVAL = "- Section interval: {interval:.3f} mm centre to centre{thickness}."
THICKNESS = ", sections {:.3f} mm thick"
THICKNESS_ONLY = "- Section thickness: {:.3f} mm."
STACK_ANGLES = "- Cutting angles: pitch {pitch:.2f} deg, yaw {yaw:.2f} deg, as supplied."
STARTING_ANGLES = (
    "- Cutting angles: pitch {pitch:.2f} deg, yaw {yaw:.2f} deg, a starting "
    "setting, not a measurement of this brain."
)
MIXED_ANGLES = (
    "- Cutting angles: these differ between sections, as supplied; each "
    "status row carries its own cutting_angles_deg. Writing angles sets one angle for "
    "every section; a registration made at a candidate plane gives its section its own."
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
POSITIONS_GIVEN = (
    "- The positions shown were given with the job, and placing the sections is not part "
    "of what is asked: keep them, because the person's own work rests on them. If a "
    "section's anatomy clearly does not match its place, say so in your summary rather "
    "than move it."
)
TRANSFORMS_GIVEN = (
    "- The sections' linear transforms, orientation included, were given with the job "
    "and aligning them is not part of what is asked: keep them, because the warps are "
    "meant to start from them. If one is clearly wrong, say so in your summary."
)
ORIENTATION_GIVEN = (
    "- The orientation shown was given with the job and aligning the sections is not "
    "part of what is asked: keep it, and say so in your summary if a section is clearly "
    "turned or mirrored."
)
CANVAS = (
    "- Sections are drawn at their physical size from their pixel size (scale "
    "1.0); a reply says so when a section has none."
)
CHANNELS_SHARED = "- Raw channels of every section's file: {names}."
CHANNELS_PER_SECTION = "- Raw channels of each section's file: {names}."
PREPROCESSED_FACT = (
    "- The default section image `preprocessed` is the file as read, in gray, unenhanced."
)
CELLS = (
    "- Cell maps from the user (segmented cells, by channel): {named}. A channel's "
    "density shows where cells are dense whatever the stain; a marker's density "
    "outlines the region its cells fill, and only that region. Nothing is drawn from them "
    "until you ask: `job.section(name).cell_density(channel, kernel_um=60)` draws a channel's "
    "density on the section's fixed image grid, for a section with a cell table and no useful "
    "stain, or a marker used as an anatomical landmark. A fit takes it as its fixed image: "
    "`langslice.register`'s fixed or section_image of `langslice.engines.spomialign`, alone or "
    "stacked as a channel beside a stain (arrays on the fixed image grid, channels last). "
    "export_maps writes every channel's cells with their atlas region (cells_ccf.csv)."
)
ATLAS_IMAGES = "- Atlas images: {images}."
DEFAULT_NISSL = (
    " In a fit, the moving image `{nissl}` (the default) means `{image}` here; it is not a "
    "section image."
)
PICTURE_SIZE = (
    "- Picture size is yours to choose: `resolution`, {low} to {high} pixels "
    "on the long edge. A picture twice as wide shows finer anatomy and costs "
    "about four times the context."
)
BORROWED = (
    "- `{borrowed}`: the Nissl template of {atlas} (the Blue Brain averaged "
    "Nissl, registered to the CCFv3 annotation), resampled onto this atlas's "
    "grid."
)

SCRIPTS = "Scripts:"
SCRIPT_PYTHON = (
    "- You also have a shell and file tools, and you are not limited to LangSlice's tools: "
    'use any code or package you judge best. The job\'s own Python is `"{python}"`.'
)
SCRIPT_LIBRARY = (
    '- `langslice.open_job(r"{brain}")` opens a job in a script, every tool a method of '
    "it. `help(langslice)` says where to find every class and function a script uses (the fits, "
    "the other engines, masks and pieces), and `help(name)` gives a name's arguments; "
    "`{brain_card}` ends with worked examples. `{engines_doc}` says what each engine is "
    "built for, what its paper and LangSlice's tests found it does well and badly, and how long "
    "it takes. The engines are optional: a fit you write yourself, in torch or any other "
    "package, is as much a route, and the atlas planes and the sampler are there for it."
)
SCRIPT_OWN_LIBRARY = (
    "- The library in `{library}` was built and extended by agents doing this same task before "
    "you. It is yours to read, use and change where it falls short: your edits apply to your next "
    "import and your next fit, and stay with you. The shared GPU queue, the window and how "
    "results are saved are not part of it."
)
SCRIPT_WRITES = (
    "- `job.section(name)` makes your result for a section as a registration (`placed_at`, "
    "`transform_from`, `deformation_from`) and `job.write([registration, ...])` writes it: only "
    "what is written counts, and the tools and your scripts see each other's writes."
)
SCRIPT_PICTURES = (
    "- A script's pictures are files (`job.pictures.show` saves one): open them to see them."
)
SCRIPT_OPEN = (
    "- Nothing masks or preprocesses unless you ask, and each step is a call of its own: when "
    "one fails, change that step, not the pipeline."
)
SCRIPT_WAIT = (
    "- Run a long script in your shell's background mode and keep reading sections; an engine "
    "call over several sections prints a line as each one ends."
)
SCRIPT_MACHINE = (
    "- This computer has {machine}. LangSlice's engines run in one service the machine's "
    "agents share, up to {slots} fits on the GPU at once: one call over many sections costs "
    "less than many calls. Wrap torch work of your own in `with langslice.gpu_turn(device):`. "
    "Elastix runs on the CPU and is quick; FireANTs and SPOmiAlign run on "
    "torch and take many times longer without a GPU."
)
SCRIPT_FILES = (
    "- Keep your scripts in `{scripts}` and your other files in `{scratch}`; `{card}` "
    "describes the job folder's files."
)
SCRIPT_BRAINS = (
    "- Each brain is a job of its own: a script opens it with "
    '`langslice.open_job(r"<its folder>")`, and an engine call fits one brain\'s sections. '
    "A script you wrote for one brain can run on the next with that brain's own readings. "
    "Read each brain's key sections, cutting angles and damage from its own sections: each "
    "was cut, mounted and stained on its own. Read a brain's opening pages when you start on "
    "it, since pictures of brains you have not reached crowd your context. Keep what you "
    "learn about each brain in a note in `{scratch}`: when your context is compacted, "
    "files stay and details go. Submit each brain when it is done; the work is done when "
    "every brain is submitted."
)
SCRIPT_AGENT_FILES = (
    "- Keep your scripts in `{scripts}` and your other files in `{scratch}`, "
    "shared by all your brains; each brain's folder holds its job files (its AGENTS.md "
    "describes them)."
)

ONE_ROLE = 'Register the brain {name} in {folder}. Call start_job(image_folder="{folder}") first.'
BRAINS_ROLE = (
    "Register the brains of project {project} given to you: {listed}. Open each first with "
    'start_job(image_folder="<its folder>").'
)
OPENING_BRAIN = (
    'Opening pictures of {name}: show_stack(brain="{name}", page=1) and the pages after it that '
    "start_job names."
)
MCP_SERVED = (
    'Your MCP tools are {served}; pass brain="<name>" to every one but start_job. '
    "Every other tool named here is a method of a brain's job in your scripts "
    "(`job.TOOL(...)`, with the same arguments; `help(job.TOOL)` describes each)."
)
BRAIN_NOTES = "About {name}: {notes}"
PERSON_INSTRUCTIONS = "The person's instructions:"
REVIEW_OPEN = (
    "A person reviewed the registration of {name} in the LangSlice window and left "
    "{comments} on {sections}. `job.review_comments()` in a script shows each with the box it "
    "marks; work on them first."
)
BRAIN_STATUS = "Brain {name} as it stands:"
STATUS_TABLE = (
    "Status table (filename, position, '(initial)' for a position still at "
    "the job's initial spacing, spacing to the next section, flags):\n"
    "{table}\n\nRecent run notes:\n{notes}"
)
NO_RUN_NOTES = "- (none)"
RECENT_NOTES = 12

CRITIQUE = (
    "Review the registration of the brain {name}, which another agent made with LangSlice. "
    "You did not make it, and you change nothing: you only look and report.\n\n"
    'Call start_job(image_folder="{folder}") first; pass brain="{name}" to every other '
    "tool. status lists the sections and what each holds, show_stack pages show the whole "
    'stack, look(mode="overlay") draws sections with the atlas borders over them, and look\'s '
    "zoom looks closer at a part of one.\n\n"
    "Look at every section as a picky neuroanatomist would. Judge by eye, by how well visibly "
    "distinct structures (the tissue outline, ventricles, fibre tracts, layers, nuclei) lie on "
    "their atlas regions: overlap and similarity scores such as Dice, IoU or image correlation "
    "are poor stand-ins for accuracy (Rohlfing 2012, IEEE Transactions on Medical Imaging "
    "31:153).\n\n"
    "Answer with the problems, worst first, at most five. For each: the sections it touches, "
    "what is wrong in anatomical terms (structures the section shows and the atlas at its "
    "place does not, cutting angles the anatomy contradicts, borders off the tissue, a warp "
    "that bends tissue it should not), and what a fix would change. Then say in a line what "
    "is right, and what you could not judge. If nothing is worth fixing, say so."
)
JUDGE = (
    "Pick the better registration of each section below. Each section is drawn twice, as A "
    "and B, the same way: the section with the atlas borders over it. You do not know how "
    "either was made, and nothing else tells you. Judge by eye, by how well visibly distinct "
    "structures (the tissue outline, ventricles, fibre tracts, layers, nuclei) lie on their "
    "atlas regions. Open both pictures of a section before you judge it.\n\n"
    "{pairs}\n\n"
    "Answer one line per section: its name, A or B, and one sentence on why. Write `same` "
    "when neither is better."
)


def _fits(spec: JobSpec) -> bool:
    return spec.has("transform") or spec.has("nonlinear")


@dataclass(frozen=True)
class Brain:
    """One brain of a launch: its name, the folder ``start_job`` names, its job and settings,
    and the largest picture its door draws."""

    name: str
    start_folder: str
    layout: JobLayout
    spec: JobSpec
    state: Stack
    workspace: Workspace
    max_resolution: int
    notes: str = ""


def raw_channels(workspace: Workspace, state: Stack) -> Channels:
    """The sections' raw channel names: one list when every section shares it, else each
    section's by filename (a section whose file does not read is left out)."""
    named: dict[str, list[str]] = {}
    for section in state.in_order():
        try:
            named[section.id] = list(workspace.channel_names(section.id))
        except IMAGE_FAILURES:
            continue
    distinct = {tuple(names) for names in named.values()}
    return list(next(iter(distinct))) if len(distinct) == 1 else named


def untouched(state: Stack) -> bool:
    """Whether no section has been placed, aligned or marked and no run note added: the status
    table would only repeat placeholder positions."""
    return all(note.startswith("ingest:") for note in state.notes) and all(
        section.position_source == INITIAL
        and section.transform is None
        and section.deformation is None
        and not section.damaged_regions
        for section in state.in_order()
    )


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
    noted = [s.id for s in ordered if s.id in (spec.inputs.damaged or {})]
    if noted:
        facts.append(NOTED.format(sections=", ".join(noted)))
    return facts


def _given_facts(spec: JobSpec) -> list[str]:
    facts = [] if spec.has("position") else [POSITIONS_GIVEN]
    if spec.has("transform"):
        return facts
    return [*facts, TRANSFORMS_GIVEN if spec.has("nonlinear") else ORIENTATION_GIVEN]


def _stack_facts(brain: Brain) -> list[str]:
    spec, state, workspace = brain.spec, brain.state, brain.workspace
    low, high = workspace.position_range
    low_end, high_end = workspace.axis_ends
    axis = PLANE_AXIS_LABEL.get(state.plane, "AP")
    facts = [RANGE.format(axis=axis, low=low, high=high, low_end=low_end, high_end=high_end)]
    if spec.interval_mm is not None:
        thickness = "" if spec.thickness_mm is None else THICKNESS.format(spec.thickness_mm)
        facts.append(INTERVAL.format(interval=spec.interval_mm, thickness=thickness))
    elif spec.thickness_mm is not None:
        facts.append(THICKNESS_ONLY.format(spec.thickness_mm))
    if state.mixed_angles:
        facts.append(MIXED_ANGLES)
    else:
        pitch, yaw = state.stack_angles
        words = STACK_ANGLES if spec.inputs.angles is not None else STARTING_ANGLES
        facts.append(words.format(pitch=pitch, yaw=yaw))
    facts += _section_facts(spec, state) + _given_facts(spec)
    if spec.has("transform"):
        facts.append(CANVAS)
    return facts + [f"- {fact.strip()}" for fact in spec.facts if fact.strip()]


def _cell_facts(channels: Sequence[CellChannel]) -> list[str]:
    if not channels:
        return []
    named = "; ".join(
        f"`{channel.name}`" + (f" ({channel.marker})" if channel.marker else "")
        for channel in channels
    )
    return [CELLS.format(named=named)]


def _image_facts(brain: Brain) -> list[str]:
    """The raw channels, the section images, the user's cell maps, the atlas images and the
    picture size."""
    channels = raw_channels(brain.workspace, brain.state)
    facts: list[str] = []
    if isinstance(channels, list) and channels:
        facts.append(CHANNELS_SHARED.format(names=", ".join(channels)))
    elif isinstance(channels, dict) and channels:
        listed = "; ".join(f"{name}: {', '.join(names)}" for name, names in channels.items())
        facts.append(CHANNELS_PER_SECTION.format(names=listed))
    facts.append(PREPROCESSED_FACT)
    facts += _cell_facts(brain.spec.image_settings().cell_channels)
    atlas_channels = available_atlas_channels(brain.workspace)
    images = [name for name in atlas_channels if name not in (BORDERS, NISSL)]
    if images:
        line = ATLAS_IMAGES.format(images=", ".join(images))
        nissl = default_image(cast("object", brain.workspace.atlas))
        if nissl:
            line += DEFAULT_NISSL.format(nissl=NISSL, image=nissl)
        facts.append(line)
    facts.append(PICTURE_SIZE.format(low=MIN_RESOLUTION, high=brain.max_resolution))
    if BORROWED_NISSL in atlas_channels:
        facts.append(BORROWED.format(borrowed=BORROWED_NISSL, atlas=AUGMENTED_ATLAS))
    return facts


def statement(brains: Sequence[Brain]) -> str:
    """The job statement of a run over one brain or several: what to do and how (from the first
    brain's settings: a project asks every brain for the same steps), the facts every brain
    shares, once, then each brain's own."""
    first = brains[0]
    each = [_stack_facts(brain) + _image_facts(brain) for brain in brains]
    shared = [line for line in each[0] if all(line in held for held in each)]
    several = len(brains) > 1
    if several:
        opening = SEVERAL_BRAINS.format(
            count=len(brains), names=", ".join(brain.name for brain in brains)
        )
    else:
        opening = ONE_BRAIN.format(
            count=len(first.state.slices),
            plane=first.state.plane,
            atlas=first.state.atlas,
            species=first.workspace.species,
        )
    spec = first.spec
    jobs = [
        words
        for task, words in (
            ("position", JOB_POSITIONS_AND_ANGLES),
            ("transform", JOB_TRANSFORM_AND_ORIENTATION),
            ("nonlinear", JOB_SOME_DEFORMATIONS),
        )
        if spec.has(task)
    ]
    parts = [
        STATEMENT.format(
            opening=opening,
            goal=GOAL,
            each=FOR_EACH_BRAIN if several else "",
            job="; ".join(jobs) or JOB_REVIEW,
            method="\n".join(text for text, stands in PRINCIPLES if stands(spec)),
            of_every=OF_EVERY_BRAIN if several else "",
            facts="\n".join(shared),
        )
    ]
    if several:
        for brain, shown in zip(brains, each, strict=True):
            own = "".join(f"\n{line}" for line in shown if line not in shared)
            parts.append(
                BRAIN_FACTS.format(
                    name=brain.name,
                    count=len(brain.state.slices),
                    plane=brain.state.plane,
                    atlas=brain.state.atlas,
                    species=brain.workspace.species,
                    own=own,
                )
            )
    return "\n\n".join(parts)


def folder_slots(own: str | Path, brain: str | Path) -> dict[str, str]:
    """The path slots of the paragraph on scripts: ``brain`` a brain's job folder, its
    ``brain_card`` and ``engines_doc``, and the agent's own folder's ``scripts``, ``scratch``
    and ``card``."""
    folder = Path(own)
    return {
        "brain": str(brain),
        "brain_card": str(Path(brain) / "AGENTS.md"),
        "engines_doc": str(Path(brain) / "ENGINES.md"),
        "scripts": str(folder / "scripts"),
        "scratch": str(folder / "scratch"),
        "card": str(folder / "AGENTS.md"),
    }


def scripting(*, several: bool, library: bool = False) -> str:
    """The paragraph on scripts, its slots open: :func:`folder_slots`' and ``python``,
    ``machine``, ``slots``, and ``library`` with *library*."""
    return "\n".join(
        (
            SCRIPTS,
            SCRIPT_PYTHON,
            SCRIPT_LIBRARY,
            *((SCRIPT_OWN_LIBRARY,) if library else ()),
            *((SCRIPT_BRAINS,) if several else ()),
            SCRIPT_WRITES,
            SCRIPT_PICTURES,
            SCRIPT_OPEN,
            SCRIPT_WAIT,
            SCRIPT_MACHINE,
            SCRIPT_AGENT_FILES if several else SCRIPT_FILES,
        )
    )


def review_lines(name: str, layout: JobLayout, state: Stack) -> list[str]:
    """The line on brain *name*'s review comments still open; none without one."""
    still_open = [c for c in read_comments(layout) if not revised(c, state)]
    if not still_open:
        return []
    sections = list(dict.fromkeys(c.section for c in still_open))
    count = "a comment" if len(still_open) == 1 else f"{len(still_open)} comments"
    named = ", ".join(sections) if len(sections) <= 3 else f"{len(sections)} sections"
    return [REVIEW_OPEN.format(name=name, comments=count, sections=named)]


def launch_text(
    brains: Sequence[Brain],
    *,
    served: Sequence[str],
    scripts: str,
    project: str = "",
    instructions: str = "",
) -> str:
    """The prompt that launches a registering agent on *brains*: the role line, the statement,
    each brain's opening, notes, open review comments and status, the MCP tools (*served*),
    the paragraph on *scripts* and the person's *instructions*."""
    if len(brains) > 1:
        listed = ", ".join(f"{brain.name} ({brain.start_folder})" for brain in brains)
        role = BRAINS_ROLE.format(project=project, listed=listed)
    else:
        role = ONE_ROLE.format(name=brains[0].name, folder=brains[0].start_folder)
    lines = [role, "", statement(brains), ""]
    for brain in brains:
        lines.append(OPENING_BRAIN.format(name=brain.name))
        if brain.notes.strip():
            lines.append(BRAIN_NOTES.format(name=brain.name, notes=brain.notes))
        lines += review_lines(brain.name, brain.layout, brain.state)
        if not untouched(brain.state):
            recent = [f"- {note}" for note in brain.state.notes[-RECENT_NOTES:]]
            table = STATUS_TABLE.format(
                table=status_text(brain.state), notes="\n".join(recent) or NO_RUN_NOTES
            )
            lines += [BRAIN_STATUS.format(name=brain.name), table, ""]
    lines += [MCP_SERVED.format(served=f"{', '.join(served[:-1])} and {served[-1]}"), "", scripts]
    if instructions.strip():
        lines += ["", PERSON_INSTRUCTIONS, instructions.strip()]
    return "\n".join(lines)


def critique_prompt(name: str, folder: str | Path) -> str:
    """The prompt that launches a reviewer on brain *name*, whose job folder is *folder*."""
    return CRITIQUE.format(name=name, folder=folder)


def judge_prompt(pairs: Sequence[tuple[str, str | Path, str | Path]]) -> str:
    """The prompt of the blind comparison of *pairs*: ``(section, A, B)``, each a picture
    file."""
    listed = "\n".join(f"- {section}: A {a}, B {b}" for section, a, b in pairs)
    return JUDGE.format(pairs=listed)
