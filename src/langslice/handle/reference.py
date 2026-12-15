"""``LIBRARY.md`` in a job folder: every class and function a script uses, in one file.

Agents spent many calls on ``help(...)`` (``atlas.planes``, ``mark_damage``,
``SectionMask``, the engines most of all) and dumped ``help(job)``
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


PIECE_EXAMPLE = """## Worked example: a piece of tissue fitted on its own

A cerebellum cut free of the rest of a section, fitted to the atlas
cerebellum alone and joined back to the body's warp. The section, the split
width and the regions are this example's: `job.atlas.tree` gives this atlas's
acronyms. Look at the picture before writing it with `job.write([joined])`.
A piece is cut off where the section's written transform does not reach the
place its own fit carries it to (`help(section.pieces_deformation)`).

```python
import langslice
from langslice import AtlasMask, SectionMask

job = langslice.open_job(r"{folder}")
section = job.section("s017")
body, loose = SectionMask.pieces(section, split_um=150)[:2]
regions = job.atlas.regions(["CB"])
start = section.initial_transform(regions, tissue=loose)
prepared = (langslice.StainPreparation(),)
fitted = langslice.register(
    [section],
    langslice.ElastixAffineRegistration(transform="similarity"),
    preprocess=prepared,
    fixed_mask=loose,
    moving_mask=AtlasMask.from_regions(regions).grow(300),
    initial_transform=start,
)
warped = langslice.register(
    [section], langslice.FireantsSyNRegistration(), preprocess=prepared, fixed_mask=body
)
joined = section.pieces_deformation(
    [(body, warped[0].map), (loose, fitted[0].matrix)],
    note="the cerebellum fitted on its own",
)
print(job.pictures.show(joined.picture())[0].path)
```
"""


def library_text(folder: str) -> str:
    """The text of ``LIBRARY.md`` for the job in *folder*."""
    from langslice import engines
    from langslice.core.geometry import transforms
    from langslice.core.geometry.image import Image
    from langslice.engines import stackfit
    from langslice.engines.stackfit import losses
    from langslice.handle.job import JobHandle
    from langslice.library.atlas import Atlas
    from langslice.library.masks import AtlasMask, SectionMask
    from langslice.library.pictures import Pictures
    from langslice.library.proposal import Proposal
    from langslice.library.proposals import Proposals
    from langslice.library.section import Section, SectionRaster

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
    lines += _class_lines(Proposal, "Proposal (langslice.Proposal)")
    lines += _class_lines(
        Proposals, "Proposals (langslice.Proposals; what langslice.engines returns)"
    )
    lines += _class_lines(SectionMask, "SectionMask (langslice.SectionMask)")
    lines += _class_lines(AtlasMask, "AtlasMask (langslice.AtlasMask)")
    lines += _class_lines(SectionRaster, "SectionRaster (section.raster)")
    lines += _function_lines(engines, engines.__all__, "langslice.engines")
    lines += _class_lines(Image, "Image (langslice.Image; section.image, job.atlas.reslice)")
    lines += _function_lines(
        transforms,
        ("AffineTransform", "DisplacementField", "CompositeTransform", "resample"),
        "Transforms (langslice.AffineTransform, ...; RegistrationResult.transform)",
    )
    lines += _function_lines(stackfit, stackfit.__all__, "langslice.engines.stackfit")
    names = [
        name
        for name in vars(losses)
        if not name.startswith("_")
        and inspect.isfunction(getattr(losses, name))
        and getattr(losses, name).__module__ == losses.__name__
    ]
    lines += _function_lines(losses, names, "langslice.engines.stackfit.losses")
    lines.append(PIECE_EXAMPLE.replace("{folder}", folder))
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
