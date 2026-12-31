"""The reviewers' prompts: the critique of a submitted brain and the blind comparison.

The person asks for the review in the project (:class:`~langslice.job.project.ProjectReview`);
the main agent runs it. A reviewer is a fresh agent that did not register the brain: the
critique names the brain's problems, worst first, and the comparison judges each section a fix
changed, drawn twice as A and B without saying which is the fix.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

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


def critique_prompt(name: str, folder: str | Path) -> str:
    """The prompt that launches a reviewer on brain *name*, whose job folder is *folder*."""
    return CRITIQUE.format(name=name, folder=folder)


def judge_prompt(pairs: Sequence[tuple[str, str | Path, str | Path]]) -> str:
    """The prompt that launches the blind comparison of *pairs*: ``(section, A, B)``, each
    picture a file."""
    listed = "\n".join(f"- {section}: A {a}, B {b}" for section, a, b in pairs)
    return JUDGE.format(pairs=listed)
