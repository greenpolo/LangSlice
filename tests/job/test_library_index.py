"""A coding agent finds every tool of a job, with its arguments, from ``help(job)``."""

from __future__ import annotations

import inspect
import pydoc
from pathlib import Path

import langslice
from langslice.verbs.handle import JobHandle
from langslice.verbs.tools import TOOLS
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS

NOUN_NAMES = ("sections", "section", "atlas", "pictures", "write")
TOOL_NAMES = tuple(TOOLS)


def test_the_package_help_names_every_way_in() -> None:
    text = inspect.getdoc(langslice) or ""
    named = ["help(job)", "LIBRARY", "AGENTS.md", *langslice.__all__]
    absent = [name for name in named if name != "__version__" and name not in text]
    assert not absent, f"help(langslice) does not name {absent}"


def test_help_of_a_job_lists_every_tool_with_its_arguments(images: Path) -> None:
    with langslice.create_job(images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM) as job:
        text = pydoc.render_doc(job, renderer=pydoc.plaintext)
        verbs = job.verbs
        unlisted = [name for name in verbs if f"- {name}: " not in text]
        unsigned = [
            name for name in verbs if f"{name}{inspect.signature(getattr(job, name))}" not in text
        ]
        undocumented = [name for name in verbs if not inspect.getdoc(getattr(job, name))]
    assert verbs
    assert not unlisted, f"help(job)'s index leaves out {unlisted}"
    assert not unsigned, f"help(job) shows no signature for {unsigned}"
    assert not undocumented, f"these tools have no docstring: {undocumented}"


def test_no_tool_takes_the_name_of_one_of_the_jobs_things() -> None:
    """Every tool is a method of the job handle, beside ``job.atlas``,
    ``job.sections``, ``job.section``, ``job.pictures`` and ``job.write``: a
    tool of one of those names would hide it."""
    taken = sorted(set(NOUN_NAMES) & set(TOOL_NAMES))
    assert not taken, f"these tools hide the job's own things: {taken}"
    owned = {name for name in vars(JobHandle) if not name.startswith("_")}
    assert set(NOUN_NAMES) <= owned
    hidden = sorted(owned & set(TOOL_NAMES))
    assert not hidden, f"these tools hide the handle's own members: {hidden}"
