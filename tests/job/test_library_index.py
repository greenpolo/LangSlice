"""A coding agent finds every tool of a job, with its arguments, from ``help(job)``, and every way
in from ``help(langslice)``."""

from __future__ import annotations

import inspect
import pydoc

import langslice
from langslice.verbs.events import TOOL_NAMES
from langslice.verbs.handle import JobHandle
from tests.slab_job import POSITIONS, slab_job

NOUN_NAMES = ("sections", "section", "atlas", "pictures", "write")


def test_the_package_help_names_every_way_in() -> None:
    text = inspect.getdoc(langslice) or ""
    named = ["help(job)", "LIBRARY", "AGENTS.md", *langslice.__all__]
    assert not [name for name in named if name != "__version__" and name not in text]


def test_help_of_a_job_lists_every_tool_with_its_arguments_beside_its_things() -> None:
    """A tool named as one of ``job.atlas``, ``job.sections``, ``job.section``, ``job.pictures``
    and ``job.write`` would hide it."""
    with slab_job(positions=POSITIONS) as job:
        text = pydoc.render_doc(job, renderer=pydoc.plaintext)
        assert not [name for name in TOOL_NAMES if f"{name}(self" not in text]
        assert not [name for name in TOOL_NAMES if not inspect.getdoc(getattr(job, name))]
    assert not set(NOUN_NAMES) & set(TOOL_NAMES)
    assert set(NOUN_NAMES) | set(TOOL_NAMES) <= set(vars(JobHandle))
