"""A script finds every part of the library from ``help()``.

A coding agent learns the library by calling ``help(langslice)``,
``help(job)`` and ``help(job.context)``. These tests hold that every tool of
a job is a method ``help(job)`` lists with its arguments, and that every
public name a script reaches (the package, the job handle, the context and
its parts, :mod:`langslice.plugin_api`) says what it does in a
docstring.
"""

from __future__ import annotations

import inspect
import pydoc
from pathlib import Path

import langslice
import langslice.plugin_api as plugin_api
from langslice.handle.job import JobHandle, first_sentence, noun_index
from langslice.handle.script_context import ScriptContext
from langslice.job.settings.tool_table import tools_for
from langslice.library.atlas import Atlas
from langslice.library.exchange import Exchange
from langslice.library.picture import Picture
from langslice.library.pictures import Pictures
from langslice.library.proposal import Proposal
from langslice.library.section import Section
from langslice.library.writes import Writes
from langslice.toolbox.catalog import verbs_for
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS

SCRIPT_CLASSES = (
    JobHandle,
    ScriptContext,
    Atlas,
    Section,
    Proposal,
    Exchange,
    Writes,
    Pictures,
    Picture,
)
MIN_DOC_WORDS = 3
NOUN_NAMES = ("sections", "section", "atlas", "pictures", "write")
TOOL_NAMES = (*tools_for(), *verbs_for())


def undocumented_members(owner: type) -> list[str]:
    return [
        f"{owner.__name__}.{name}"
        for name, member in inspect.getmembers(owner)
        if not name.startswith("_")
        and (callable(member) or isinstance(member, property))
        and len((inspect.getdoc(member) or "").split()) < MIN_DOC_WORDS
    ]


def test_every_public_name_a_script_reaches_has_a_docstring() -> None:
    missing = [name for owner in SCRIPT_CLASSES for name in undocumented_members(owner)]
    missing += [
        f"langslice.{name}"
        for name in langslice.__all__
        if callable(getattr(langslice, name))
        and len((inspect.getdoc(getattr(langslice, name)) or "").split()) < MIN_DOC_WORDS
    ]
    missing += [
        f"plugin_api.{name}"
        for name in plugin_api.__all__
        if (
            inspect.isclass(getattr(plugin_api, name))
            or inspect.isfunction(getattr(plugin_api, name))
        )
        and len((inspect.getdoc(getattr(plugin_api, name)) or "").split()) < MIN_DOC_WORDS
    ]
    assert not missing, "Give each a docstring that says what it does:\n" + "\n".join(missing)
    assert undocumented_members(
        type("Bare", (), {"tool": lambda self: None, "quiet": property(lambda self: 1)})
    )


def test_the_package_help_names_every_way_in() -> None:
    text = inspect.getdoc(langslice) or ""
    named = ["help(job)", "help(job.context)", "plugin_api", "AGENTS.md", *langslice.__all__]
    absent = [name for name in named if name != "__version__" and name not in text]
    assert not absent, f"help(langslice) does not name {absent}"


def test_help_of_a_job_lists_every_tool_with_its_arguments(images: Path) -> None:
    with langslice.create_job(
        images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"
    ) as job:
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


def test_help_of_a_job_indexes_the_atlas_a_section_and_the_pictures(images: Path) -> None:
    with langslice.create_job(
        images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM, preprocess="none"
    ) as job:
        text = pydoc.render_doc(job, renderer=pydoc.plaintext)
        section = job.section(next(iter(POSITIONS)))
        shown = repr(section), repr(job.atlas)
    members = {
        Atlas: (
            "planes",
            "regions",
            "find",
            "partition",
            "volume",
            "placement_of",
            "name",
            "images",
        ),
        Section: (
            "frame",
            "raster",
            "tissue_mask",
            "fit_size",
            "fit_um_per_px",
            "to_atlas_um",
            "plane",
            "image_names",
            "overlay",
        ),
        Proposal: ("at", "matrix", "map", "picture", "summary"),
        Pictures: ("positioning_picture", "sheet", "show", "saved"),
        Picture: ("atlas_um",),
    }
    listed = noun_index()
    for owner, names in members.items():
        for name in names:
            assert f"- .{name}" in listed, f"the index leaves out {name}"
            opening = " ".join((inspect.getdoc(getattr(owner, name)) or "").split()[:5])
            assert opening in " ".join(listed.split()), f"the index's line for {name} drifted"
    assert "- facts: id, index, file_size" in listed and "self" not in listed
    assert "- .volume(kind='template', *, um=None)" in listed
    assert "- .name: The BrainGlobe atlas name, such as ``allen_mouse_25um``." in listed
    assert first_sentence(Atlas.species) == "The atlas's species."
    assert all(line.strip() in text for line in listed.splitlines()[:6])
    assert "mm pitch" in shown[0] and "um/px" in shown[0]
    assert "shape" in shown[1] and "template" in shown[1]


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
