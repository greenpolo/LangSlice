"""``LIBRARY.md`` in a job folder: every class and function a script uses, in one file.

Agents spent many calls on ``help(...)`` (``atlas.planes``, ``mark_damage``,
``SectionMask``, ``engines.elastix`` most of all) and dumped ``help(job)``
into files. :func:`library_text` reads the library itself with
:mod:`inspect` (each public method's signature and its docstring's first
paragraph), so the file is never out of step with the code; ``init`` and
``launch`` write it beside ``TOOLS.md``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

LIBRARY_FILE = "LIBRARY.md"


def _first_paragraph(thing: Any) -> str:
    doc = inspect.getdoc(thing) or ""
    paragraph = doc.split("\n\n", 1)[0]
    return " ".join(paragraph.split())


def _signature(thing: Callable[..., Any], name: str) -> str:
    try:
        held = str(inspect.signature(thing))
    except (TypeError, ValueError):
        held = "(...)"
    return f"{name}{held.replace('(self, ', '(').replace('(self)', '()')}"


def _members(cls: type) -> Iterable[tuple[str, Any]]:
    for name, member in inspect.getmembers(cls):
        if name.startswith("_"):
            continue
        yield name, member


def _class_lines(cls: type, title: str) -> list[str]:
    lines = [f"## {title}", "", _first_paragraph(cls), ""]
    for name, member in _members(cls):
        if isinstance(member, property):
            lines.append(f"- `{name}` (property): {_first_paragraph(member)}")
        elif inspect.isfunction(member) or inspect.ismethod(member):
            lines.append(f"- `{_signature(member, name)}`: {_first_paragraph(member)}")
    return [*lines, ""]


def _function_lines(module: Any, names: Iterable[str], title: str) -> list[str]:
    lines = [f"## {title}", "", _first_paragraph(module), ""]
    for name in names:
        member = getattr(module, name)
        if inspect.isclass(member):
            lines.append(f"- `{name}` (class): {_first_paragraph(member)}")
        elif callable(member):
            lines.append(f"- `{_signature(member, name)}`: {_first_paragraph(member)}")
        else:
            lines.append(f"- `{name}`: {_first_paragraph(member)}")
    return [*lines, ""]


def library_text(folder: str) -> str:
    """The text of ``LIBRARY.md`` for the job in *folder*."""
    from langslice import engines
    from langslice.doors.library.handle import JobHandle
    from langslice.engines import stackfit
    from langslice.engines.stackfit import losses
    from langslice.plugins.atlas import Atlas
    from langslice.plugins.masks import AtlasMask, SectionMask
    from langslice.plugins.pictures import Pictures
    from langslice.plugins.proposal import Proposal
    from langslice.plugins.proposals import Proposals
    from langslice.plugins.section import Section, SectionRaster

    lines = [
        "# LangSlice library",
        "",
        f'`import langslice; job = langslice.open_job(r"{folder}")`. Every class and '
        "function a script uses: its signature and the first paragraph of its help; "
        "`help(...)` gives the rest. Written from the library itself by `init` and "
        "`launch`.",
        "",
    ]
    lines += _class_lines(JobHandle, "job (`langslice.open_job`)")
    lines += _class_lines(Section, "job.section(name), job.sections")
    lines += _class_lines(Atlas, "job.atlas")
    lines += _class_lines(Pictures, "job.pictures")
    lines += _class_lines(Proposal, "Proposal")
    lines += _class_lines(Proposals, "Proposals (what langslice.engines returns)")
    lines += _class_lines(SectionMask, "SectionMask (langslice.plugin_api)")
    lines += _class_lines(AtlasMask, "AtlasMask (langslice.plugin_api)")
    lines += _class_lines(SectionRaster, "SectionRaster (section.raster)")
    lines += _function_lines(engines, engines.__all__, "langslice.engines")
    lines += _function_lines(stackfit, stackfit.__all__, "langslice.engines.stackfit")
    names = [
        name
        for name in vars(losses)
        if not name.startswith("_")
        and inspect.isfunction(getattr(losses, name))
        and getattr(losses, name).__module__ == losses.__name__
    ]
    lines += _function_lines(losses, names, "langslice.engines.stackfit.losses")
    return "\n".join(lines).rstrip() + "\n"


def write_library(folder: Path) -> Path | None:
    """Write ``LIBRARY.md`` into the job *folder*; its path, or None when it
    could not be written."""
    import logging

    path = Path(folder) / LIBRARY_FILE
    try:
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write(library_text(str(folder)))
    except Exception:
        logging.getLogger(__name__).warning("Could not write %s", path, exc_info=True)
        return None
    return path
