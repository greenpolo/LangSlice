"""What each door adds after the job statement: its opening, the notes.

The launch prompt of an agent given one brain or several is one text: the role line, the
statement (:mod:`~langslice.verbs.descriptions.statement`), then for each brain its opening
pictures (:func:`opening_line`), its notes, its open review comments and, once it has been
worked on, its status table with the recent run notes (:func:`status_and_notes`); then the MCP
tools, the paragraph on scripts (:func:`scripting`) and the person's instructions. The ADK
agent's first message has the statement and the user's notes, then the opening pictures, then
the status table, as parts of their own.
"""

from __future__ import annotations

from langslice.core.stack.section import INITIAL
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import status_text
from langslice.job.folder.layout import JobLayout, read_job_file
from langslice.job.review import read_comments, revised

SCRIPTS = "Scripts:"
SCRIPT_PYTHON = (
    "- You also have a shell and file tools, and you are not limited to "
    "LangSlice's tools: use whatever you judge best for this brain, from your "
    "own code to any package or published method, beside the tools or in "
    'place of one. Run a script as `"{python}" SCRIPT [ARGS ...]`. That is '
    "the job's own Python: it imports LangSlice and every package LangSlice "
    "is installed with; `{install} PACKAGE [PACKAGE ...]` adds another."
)
SCRIPT_WAIT = (
    "- A script that runs long: run it in your shell's background mode and "
    "keep working while it runs. An engine call over several sections prints a "
    "line as each section ends and keeps the sections done so far in a folder "
    "it names first: `Proposals.load(path, job)` reads them, so you can look at "
    "the first sections while the rest run."
)
SCRIPT_LIBRARY = (
    '- In a script, `langslice.open_job(r"{brain}")` opens this job: every '
    "tool is a method of it (`{brain}/LIBRARY.md` lists every class and "
    "function a script uses with its signature: read it before `help`; "
    "`help(job.look)` "
    "gives one's arguments, which can be more than the tool's: look's "
    "`resolution` and `sheet`), without the tools' "
    "limit on pictures or sections per call. A method of your own is built "
    "from the job's own things, which `help(job)` indexes with their "
    "arguments: `job.atlas.planes` gives atlas planes at any depths and "
    "cutting angles, one or many at once, to sample the template, the region "
    "ids or named regions on (on the CPU or the GPU) and to measure each "
    "region's area on; `job.atlas.regions` resolves region names, "
    'descendants included, "<acronym>:left" for one hemisphere of the animal; '
    "`job.section(name)` gives a section's facts (position, angles, pixel "
    "size), its images and its fit grid with the atlas on it, and makes "
    "your result for it as a proposal, not written (`transform_from`, "
    "`deformation_from`, `placed_at`; `proposal.picture()` draws it, at a "
    "candidate plane with `proposal.at`); `job.pictures.sheet` tiles "
    "several pictures (a section against candidate planes) into one and "
    "`job.pictures.show` saves it for you to open. "
    "`job.write([proposal, ...])` writes proposals as one write and "
    "refuses one whose section changed since it was computed. `job.context` "
    "holds the rest (`help(job.context)`: a section image you computed, an "
    "outside engine's files). What you compute counts once it is written into "
    "the job this way or through a tool."
)
SCRIPT_SHARED = (
    "- The tools and your scripts work on the one job: each sees what the "
    "other wrote, and every write of either is kept in the section's history."
)
SCRIPT_PICTURES = (
    "- A script's pictures are files (a method's `reply.pictures` gives each "
    "one's `.path`, and `job.pictures.show` the ones you draw): open them "
    "with your file tool to see them."
)
SCRIPT_ENGINES = (
    "- Registration is ITK's, the section fixed and the atlas moving, in "
    "calls of their own: `section.image(name)` is the fixed `Image`, "
    "`job.atlas.reslice(plane, image=)` the moving `Image` at a "
    "`SlicePlane`; preprocessing steps of your choice each take "
    "and return `RegistrationInputs`; `method.register(fixed, moving, "
    "initial_transform=, fixed_mask=, moving_mask=, metric=, regularizer=, "
    "weights=)` returns a `RegistrationResult` whose `transform` maps fixed "
    "points to moving points; `section.proposal_from(result, plane)` makes "
    "it a proposal, nothing written. `langslice.register(sections, method)` "
    "is the short form: these calls for each section (and candidate planes, "
    "`at=`), proposals back. LangSlice's methods: "
    "`ElastixAffineRegistration`, an in-plane affine fitted on brightness, "
    "pixel by pixel, and `ElastixBSplineRegistration`, its B-spline "
    "deformation, on the CPU; `FireantsSyNRegistration` (or "
    "`FireantsGreedyRegistration`), a deformation fitted on brightness, and "
    "`FireantsAffineRegistration`, an affine, on the GPU; `LDDMMRegistration`, "
    "STalign's LDDMM deformation on LangSlice's velocity field, on the GPU. "
    "`register` runs "
    "no preprocessing you do not name: `preprocess=(langslice."
    "StainPreparation(),)` is LangSlice's stain preparation, its steps in "
    "order (`RescaleMovingIntensity`, `MaskMovingImage`, `Regrid`: both "
    "images on one coarser grid, `FootprintMasks`: the placed atlas "
    "footprint as the masks, `WindowFixedIntensity`, `EdgeChannel`: an edge "
    "channel at its own weight), each a step you can also name alone; "
    "`StalignPreparation()` is the preparation `stalign` runs "
    "(`MaskMovingImage(keep_mask=False)`, `SlideTissueLevels`: the section's "
    "slide 0 and tissue 1, measured or given, `AreaAverage`: each image to its "
    "own pixel size, `SquaredDeviationChannel`); "
    "`weights=` holds one weight for the first pair and one per `channels=` "
    "pair. Without a step every pixel of both images is compared as it is. "
    "`langslice.engines` has these other "
    "engines, each one call over sections that "
    "returns proposals, nothing written: "
    "`stalign`, an LDDMM deformation, or the transform and a deformation "
    "together, fitted on brightness with its own sorting of each pixel into "
    "tissue, background and artifact, on the GPU; `spomialign`, a "
    "transform or a deformation, fitted to distinctive points a "
    "pretrained image matcher pairs, so the stain need not look like the "
    "atlas, on the GPU; `emlddmm`, one smooth 3-D deformation of the whole "
    "stack and each section's transform in one fit, with the same pixel "
    "sorting, on the GPU; and `deepslice`, positions, cutting angles and a "
    "first in-plane transform for whole coronal mouse sections, read from "
    "each section alone, on the CPU. `from langslice.engines import stackfit` gives "
    "pieces for fitting the whole stack at once in torch, among them "
    "`search_depths` (each section's depth along the slicing axis at the "
    "angles given, among the candidate positions you give), `search_angles` "
    "(depths searched once, at the pair nearest the middle of the pairs "
    "given, then every pair fitted near that path in one call), "
    "`refine_stack` (the stack's pitch and yaw, size, "
    "depths and in-plane maps refined together from one placement, in "
    "seconds, with how sharply the score decides each angle), "
    "`fit_at_planes` (every section's in-plane fit at many "
    "candidate planes at once, on the GPU) and the loss `stackfit.losses.unexplained` (how "
    "much of a stain the atlas regions leave unexplained). Each one's `help` "
    "gives its arguments, among them the masks for missing tissue that some take."
)
SCRIPT_PLACE_FIRST = (
    "- Searches help in two small forms, after your own reading. A bounded "
    "depth search over a few positions around your path (`search_depths`) "
    "refines it: one run placed a stack to 32 um that way. `fit_at_planes` "
    "fits every section at a few pitches or yaws at your depths in about "
    "half a minute, for pictures to judge by eye. Searches over the whole "
    "axis or many angles cost sections times positions times angles on a GPU "
    "other agents share: in 8 of 12 past runs they took half an hour or more "
    "and were thrown away. When the GPU is busy, keep reading sections by eye "
    "rather than wait on it; a search's answer never overrules a clear "
    "reading of the anatomy, and a section you cannot place by eye at all is "
    "the one a wider search is for."
)
SCRIPT_OPEN = (
    "- Every step of these is open to a piece of your own: when one step "
    "fails, change that step rather than rebuilding the pipeline. Nothing "
    "cuts tissue on its own: every fit and search compares the whole section "
    "and the atlas footprint unless you give it a mask, as `fixed_mask=` and "
    "`moving_mask=` (`register`), `mask=` (`spomialign`, `emlddmm`) or the "
    "plane search's "
    "`StackImages.read(tissue=)` (`langslice.SectionMask`, "
    "`langslice.AtlasMask` or any array, True where it compares); "
    "`section.tissue_mask` is LangSlice's rule-based cut, every setting by "
    "name, if you want one; `job.atlas.add_image` makes an atlas "
    "image of yours (a value per region, a stain the atlas predicts) that "
    "a fit reads by name (`moving=` in `register`, `atlas_image=` in the "
    "other engines); `ElastixAffineRegistration` takes any Elastix parameter "
    "(`parameters=`) and `transform=`, `FireantsSyNRegistration` and "
    "`FireantsGreedyRegistration` take `options=`; `register`'s images, "
    "masks and start each take your own array, `Image` or transform, per "
    "section in a dict or from a callable of `(section, plane)`, and "
    "`metric=` and `regularizer=` a name, or a callable of yours for the "
    "FireANTs methods; a fit of "
    "some regions' neighbourhood only is `register` with "
    "`fixed_mask=SectionMask.from_regions(section, regions).grow(300)`, "
    "`moving_mask=AtlasMask.from_regions(regions).grow(300)` and "
    "`taper=SectionMask.from_regions(section, regions).grow(300).taper(300)`, "
    "which fades its deformation out beyond them; `register` "
    "takes `channels=`, more pairs of a section image and an atlas image "
    "compared at once, each at its weight; any object "
    "with a `register(fixed, moving, ...)` method is a method, so a solver of "
    "yours runs on the same images and its field or affine becomes a "
    "proposal; `section.overlay` "
    'takes every `look` option, `space="section"` (the section unwarped) and '
    "`acronyms=True`; `job.atlas.tree` is the region tree."
)
SCRIPT_PIECES = (
    "- A piece of tissue that came off whole (a cerebellum or olfactory bulb "
    "cut free, a hemisphere or hippocampus that drifted, a section torn "
    "across) can be fitted on its own and joined back: "
    "`SectionMask.pieces(section, split_um=)` finds the pieces (`split_um` "
    "also cuts thin bridges), a piece's own fit compares it with its own "
    "regions only (`fixed_mask=` the piece, "
    "`moving_mask=AtlasMask.from_regions(...)`, "
    "`initial_transform=section.initial_transform(regions, tissue=piece)`), and "
    "`section.pieces_deformation([(piece, map), ...])` makes one deformation "
    "in which each piece keeps its own map and the ground between them is "
    "blended. In past runs this placed a cut-off cerebellum and a drifted "
    "hippocampus that one whole-section warp had left off their outlines; on "
    "another brain, a medulla that had slid back came out no better than with "
    "one warp, and the blended ground can fold, so compare by the overlays. "
    "`{brain}/LIBRARY.md` ends with these steps written out."
)
SCRIPT_LEAVE_OUT = (
    "- Missing tissue pulls searches as it pulls fits: a stack search "
    "compares the atlas's whole outline with each section, so an atlas "
    "structure the sections lack (a lost part, one beyond the cut) draws "
    "their depths and angles toward planes without it. The PV rat 25205 run "
    "left its missing olfactory bulb out of its depth search, with a loss of "
    "its own on an atlas image from `job.atlas.add_image`, and placed its "
    "sections to 32 um, the most accurate of any run. What to leave out is "
    "yours to choose and to check by the overlays: a mask (`fixed_mask=`, "
    "`moving_mask=`, `mask=`, `AtlasMask.from_regions`) leaves "
    "it out of one call, `mark_damage` out of `stalign`, `emlddmm`, "
    "`emlddmm_plane` and `spomialign` for that section and of a `register` "
    "call given `moving_mask=~AtlasMask.from_regions(job.atlas.regions("
    "section.damaged_regions))`, and nothing is left out on its own."
)
SCRIPT_MACHINE = (
    "- This computer has {machine}. LangSlice's engines run in one service "
    "the machine's agents share, up to {slots} fits on the GPU at once, its "
    "models kept loaded between calls: one engine call over many sections "
    "and candidate planes costs less than many calls. Without a GPU, the "
    "engines that run on torch (FireANTs, STalign, emlddmm, SPOmiAlign) run "
    "on the CPU and take many times longer, and Elastix is the quick one. "
    "The library's fits and searches take their own slot; torch work of "
    "your own takes one when it runs inside "
    "`with langslice.gpu_turn(device):` (wrap that work, not the "
    "whole script). A slot taken while the GPU is busy warns with its memory "
    "and use and says which work runs well on the processor instead."
)
SCRIPT_FILES = (
    "- Keep your scripts in `{folder}/scripts/` and your other files in "
    "`{folder}/scratch/`; `{folder}/AGENTS.md` describes the job folder's "
    "files."
)
ONE_ROLE = (
    "Register the brain {name} in job folder {folder}. Call "
    'start_job(image_folder="{folder}") first: it opens the brain and gives you its tools.'
)
BRAINS_ROLE = (
    "Register the brains of project {project} given to you: {listed}. Open each first with "
    'start_job(image_folder="<its folder>"): it opens the brain and gives you its tools.'
)
OPENING_BRAIN = (
    'Opening pictures of {name}: read every page with show_stack(brain="{name}", page=1) '
    'through show_stack(brain="{name}", page={pages}) before any write to it.'
)
OPENING_BRAIN_PAGE = (
    'Opening pictures of {name}: read show_stack(brain="{name}", page=1) before any write to it.'
)
MCP_SERVED = (
    'Your MCP tools are {served}; pass brain="<name>" to each. Every other tool named here '
    "is a method of a brain's job in your scripts (`job.TOOL(...)`, with the same arguments; "
    "`help(job.TOOL)` describes each)."
)
BRAIN_NOTES = "About {name}: {notes}"
PERSON_INSTRUCTIONS = "The person's instructions:"
SCRIPT_BRAINS = (
    "- Each brain is a job of its own: a script opens it with "
    '`langslice.open_job(r"<its folder>")`, and an engine call fits one brain\'s sections. '
    "A script you wrote for one brain can run on the next with that brain's own readings. "
    "Read each brain's key sections, cutting angles and damage from its own sections: each "
    "brain was cut, mounted and stained on its own, so what one brain shows says nothing "
    "of the next. Read a brain's opening pages when you start on it: the pictures of "
    "brains you have not reached would crowd your context early. Keep what you learn about "
    "each brain in a note of your own in `{folder}/scratch/`: when your context is "
    "compacted, files stay and details go. Submit each brain when it is done; the work is "
    "done when every brain is submitted."
)
SCRIPT_AGENT_FILES = (
    "- Keep your scripts in `{folder}/scripts/` and your other files in `{folder}/scratch/`, "
    "shared by all your brains; each brain's folder holds its job files (its AGENTS.md "
    "describes them)."
)
AGENT_SCRIPT_PYTHON = (
    "- Your `python` tool runs a script of yours against this job, and you "
    "are not limited to LangSlice's tools: use whatever you judge best for "
    "this brain, from your own code to any published method LangSlice's "
    "packages give you, beside the tools or in place of one. The script runs "
    "in the job folder with the Python LangSlice runs in; the reply has its "
    "exit code, the end of what it printed and every picture it saved with "
    "`job.pictures.show`."
)
AGENT_SCRIPT_SHARED = (
    "- The tools and your scripts work on the one job: each sees what the "
    "other wrote, and every write of either is kept in the section's history. Positions, "
    "cutting angles, transforms and deformations are written from a script "
    "(`job.write`)."
)
AGENT_SCRIPTING = "\n".join(
    (
        SCRIPTS,
        AGENT_SCRIPT_PYTHON,
        SCRIPT_LIBRARY,
        AGENT_SCRIPT_SHARED,
        SCRIPT_ENGINES,
        SCRIPT_PLACE_FIRST,
        SCRIPT_OPEN,
        SCRIPT_PIECES,
        SCRIPT_LEAVE_OUT,
        SCRIPT_MACHINE,
        SCRIPT_FILES,
    )
)
USER_NOTES = "User notes:"
REVIEW_OPEN = (
    "A person reviewed the registration of {name} in the LangSlice window and left "
    "{comments} on {sections}. review_comments shows each with the box it "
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

NOTES_KEY = "notes"


def scripting(*, several: bool) -> str:
    """Return the paragraph on scripts of a launch prompt, its slots open: ``folder`` the agent's
    own folder (its scripts, scratch and Python), ``brain`` a brain's job folder (the one brain's,
    or the first of *several*), ``python``, ``install``, ``machine`` and ``slots``."""
    return "\n".join(
        (
            SCRIPTS,
            SCRIPT_PYTHON,
            SCRIPT_WAIT,
            SCRIPT_LIBRARY,
            *((SCRIPT_BRAINS,) if several else ()),
            SCRIPT_SHARED,
            SCRIPT_PICTURES,
            SCRIPT_ENGINES,
            SCRIPT_PLACE_FIRST,
            SCRIPT_OPEN,
            SCRIPT_PIECES,
            SCRIPT_LEAVE_OUT,
            SCRIPT_MACHINE,
            SCRIPT_AGENT_FILES if several else SCRIPT_FILES,
        )
    )


def untouched(state: Stack) -> bool:
    """Return whether no section has been placed, aligned or marked yet and no run notes were
    added: the status table would only repeat placeholder positions then."""
    return all(note.startswith("ingest:") for note in state.notes) and all(
        section.position_source == INITIAL
        and section.transform is None
        and section.deformation is None
        and not section.damaged_regions
        for section in state.in_order()
    )


def status_and_notes(state: Stack) -> str:
    """Return the status table with its header, then the recent run notes.

    Parameters
    ----------
    state
        The stack whose status and notes are shown.

    Returns
    -------
    str
        What the ADK agent's first message ends with, and every other
        door's statement.
    """
    recent = [f"- {note}" for note in state.notes[-RECENT_NOTES:]]
    return STATUS_TABLE.format(table=status_text(state), notes="\n".join(recent) or NO_RUN_NOTES)


def user_notes_lines(notes: str) -> list[str]:
    """Return the user's notes as statement lines.

    Parameters
    ----------
    notes
        The user's notes for the job.

    Returns
    -------
    list of str
        A blank line, the heading and the notes; none when they are empty.
    """
    if not notes.strip():
        return []
    return ["", USER_NOTES, notes]


def read_notes(layout: JobLayout) -> str:
    """Return the user's notes for the job in ``job.json``.

    Parameters
    ----------
    layout
        The job folder.

    Returns
    -------
    str
        Its ``notes``; empty when it has none or the file does not read.
    """
    try:
        record = read_job_file(layout) or {}
    except (OSError, ValueError):
        return ""
    return str(record.get(NOTES_KEY) or "")


def opening_line(name: str, pages: int) -> str:
    """Return the launch prompt's line on brain *name*'s opening: its ``show_stack`` pages."""
    template = OPENING_BRAIN_PAGE if pages == 1 else OPENING_BRAIN
    return template.format(name=name, pages=pages)


def review_lines(name: str, layout: JobLayout, state: Stack) -> list[str]:
    """Return the launch prompt's line on brain *name*'s review comments still open.

    Parameters
    ----------
    name
        The brain's name in the prompt.
    layout
        The job folder (its ``review.json``).
    state
        The stack as it stands.

    Returns
    -------
    list of str
        :data:`REVIEW_OPEN`; none when no comment is open.
    """
    still_open = [c for c in read_comments(layout) if not revised(c, state)]
    if not still_open:
        return []
    sections = list(dict.fromkeys(c.section for c in still_open))
    if len(still_open) == 1:
        count = "a comment"
    else:
        count = f"{len(still_open)} comments"
    if len(sections) <= 3:
        named = ", ".join(sections)
    else:
        named = f"{len(sections)} sections"
    return [REVIEW_OPEN.format(name=name, comments=count, sections=named)]
