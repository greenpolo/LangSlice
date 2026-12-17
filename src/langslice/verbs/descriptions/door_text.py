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

from pathlib import Path

from langslice.core.stack.section import INITIAL
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import status_text
from langslice.job.folder.layout import JobLayout, read_job_file
from langslice.job.review import read_comments, revised

SCRIPTS = "Scripts:"
SCRIPT_PYTHON = (
    "- You also have a shell and file tools, and you are not limited to LangSlice's tools: "
    'use any code or package you judge best. The job\'s own Python is `"{python}"`.'
)
SCRIPT_LIBRARY = (
    '- `langslice.open_job(r"{brain}")` opens a job in a script, every tool a method of '
    "it. `{library_doc}` documents every class and function a script uses (the fits, the "
    "other engines, the stack searches, masks and pieces), one line each: read it first, then "
    "`help(name)` when you need a name's arguments."
)
SCRIPT_OWN_LIBRARY = (
    "- The library in `{library}` was built and extended by agents doing this same task before "
    "you. It is yours to read, use and change where it falls short: your edits apply to your next "
    "import and your next fit, and stay with you. The shared GPU queue, the window and how "
    "results are saved are not part of it."
)
SCRIPT_WRITES = (
    "- `job.section(name)` makes your result for a section as a proposal (`placed_at`, "
    "`transform_from`, `deformation_from`) and `job.write([proposal, ...])` writes it: only "
    "what is written counts, and the tools and your scripts see each other's writes."
)
SCRIPT_PICTURES = (
    "- A script's pictures are files (`job.pictures.show` saves one): open them to see them."
)
SCRIPT_OPEN = (
    "- Nothing masks or preprocesses unless you ask, and each step is a call of its own: when "
    "one fails, change that step, not the pipeline."
)
SCRIPT_ENGINES = (
    "- Which fit suits which section, from one test on five brains (one per dataset, one "
    "curator each), each engine at its defaults from a start with the right turn and scale "
    "but 0.3 to 1.8 mm off in place; differences under about 50 µm are within what one "
    "curator can settle. On intact sections Elastix's B-spline (`ElastixBSplineRegistration`) "
    "and `langslice.engines.spomialign` came about 20 µm closer than FireANTs' SyN in four of "
    "five brains; neither the B-spline, STalign nor emlddmm folded. On sections in separate "
    "pieces (a detached cerebellum or bulb, cortex apart from the brainstem) SPOmiAlign, "
    "which matches features across the whole section, came 50 to 120 µm closer in three "
    "brains and about 230 µm in a rat cut horizontally, mostly by repairing an Elastix affine "
    "that had slipped; its warp folded on about half of them (over 1% of the area on one in "
    "seven). On sections holding one hemisphere (one mouse brain), every engine but "
    "SPOmiAlign stayed about 1.8 mm off from a whole-brain start, marks or not; SPOmiAlign "
    "with the lost half marked came to 0.3 mm. Started from the half that is there, Elastix "
    "with FireANTs, given the marks as its moving mask, came to 0.2 mm and beat SPOmiAlign on "
    "three sections in four: fix the start first. Sections missing most of their plane "
    "(cortex strips without the brainstem; 6 sections, 2 brains) stayed 1 to 10 mm off under "
    "every engine, SPOmiAlign furthest, until they started from the regions they hold "
    "(`section.initial_transform(regions=[...])`), which brought 5 of 6 to 0.5 to 1 mm; "
    "fitting after that did not improve them. STalign and emlddmm took tens of seconds a "
    "section, the others seconds."
)
SCRIPT_SEARCHES = (
    "- The stack searches (`stackfit.search_depths`, `search_angles`, `refine_stack`) are for "
    "sections imaged like the atlas image, such as two-photon sections against a two-photon "
    "template. On stained histology they do not set depths or angles: place by eye, and use "
    "`stackfit.fit_at_planes` at a few depths, pitches or yaws only to make pictures to compare "
    "by eye, judging the pictures, not the scores. One over the whole axis or many angles costs "
    "sections times positions times angles on the shared GPU, half an hour or more."
)
SCRIPT_WAIT = (
    "- Run a long script in your shell's background mode and keep reading sections; an engine "
    "call keeps the sections done in a folder it names first (`Proposals.load(path, job)`)."
)
SCRIPT_MACHINE = (
    "- This computer has {machine}. LangSlice's engines run in one service the machine's "
    "agents share, up to {slots} fits on the GPU at once: one call over many sections costs "
    "less than many calls. Wrap torch work of your own in `with langslice.gpu_turn(device):`. "
    "Elastix runs on the CPU and is quick; FireANTs, STalign, emlddmm and SPOmiAlign run on "
    "torch and take many times longer without a GPU."
)
SCRIPT_FILES = (
    "- Keep your scripts in `{scripts}` and your other files in `{scratch}`; `{card}` "
    "describes the job folder's files."
)
ONE_ROLE = 'Register the brain {name} in {folder}. Call start_job(image_folder="{folder}") first.'
BRAINS_ROLE = (
    "Register the brains of project {project} given to you: {listed}. Open each first with "
    'start_job(image_folder="<its folder>").'
)
OPENING_BRAIN = (
    'Opening pictures of {name}: show_stack(brain="{name}", page=1) '
    'through show_stack(brain="{name}", page={pages}).'
)
OPENING_BRAIN_PAGE = 'Opening pictures of {name}: show_stack(brain="{name}", page=1).'
MCP_SERVED = (
    'Your MCP tools are {served}; pass brain="<name>" to every one but start_job. '
    "Every other tool named here is a method of a brain's job in your scripts "
    "(`job.TOOL(...)`, with the same arguments; `help(job.TOOL)` describes each)."
)
BRAIN_NOTES = "About {name}: {notes}"
PERSON_INSTRUCTIONS = "The person's instructions:"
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
AGENT_SCRIPT_PYTHON = (
    "- Your `python` tool runs a script of yours against this job, and you are not limited to "
    "LangSlice's tools: use whatever you judge best, from your own code to any published "
    "method LangSlice's packages give you, beside the tools or in place of one. The reply has "
    "the script's exit code, the end of what it printed and every picture it saved with "
    "`job.pictures.show`."
)
AGENT_SCRIPTING = "\n".join(
    (
        SCRIPTS,
        AGENT_SCRIPT_PYTHON,
        SCRIPT_LIBRARY,
        SCRIPT_WRITES,
        SCRIPT_OPEN,
        SCRIPT_ENGINES,
        SCRIPT_SEARCHES,
        SCRIPT_MACHINE,
        SCRIPT_FILES,
    )
)
USER_NOTES = "User notes:"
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

NOTES_KEY = "notes"


def folder_slots(own: str | Path, brain: str | Path) -> dict[str, str]:
    """The path slots of the paragraph on scripts, in this system's separators: ``brain`` a
    brain's job folder, ``library_doc`` its LIBRARY.md, and the agent's own folder *own*'s
    ``scripts``, ``scratch`` and ``card`` (AGENTS.md)."""
    folder = Path(own)
    return {
        "brain": str(brain),
        "library_doc": str(Path(brain) / "LIBRARY.md"),
        "scripts": str(folder / "scripts"),
        "scratch": str(folder / "scratch"),
        "card": str(folder / "AGENTS.md"),
    }


def scripting(*, several: bool, library: bool = False) -> str:
    """Return the paragraph on scripts of a launch prompt, its slots open: those of
    :func:`folder_slots`, ``python``, ``machine`` and ``slots``; with *library*, the line on
    the agent's own copy adds the slot ``library``."""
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
            SCRIPT_ENGINES,
            SCRIPT_SEARCHES,
            SCRIPT_WAIT,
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
