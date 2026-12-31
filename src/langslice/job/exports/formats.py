"""Every format a job's registration is written in, and the one call that writes one."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeGuard, get_args

from langslice.core.refusal import RefusedError
from langslice.job.exports.placed import Progress, Written, placed, quiet
from langslice.core.stack.stack import named_section, named_sections

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionMaps
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

Format = Literal[
    "abba",
    "quicknii",
    "visualign",
    "pynutil",
    "qupath",
    "fiji",
    "napari",
    "dmc_brainmap",
    "viewer",
    "maps",
    "registration",
]
FORMATS: tuple[Format, ...] = get_args(Format)
Group = Literal["adjust", "analyse"]


@dataclass(frozen=True)
class MenuRow:
    """One format as the window's Export panel lists it, under ``group``; ``slow`` is what
    people are told while a format that takes minutes is written."""

    name: Format
    label: str
    about: str
    group: Group
    slow: str = ""


MENU: tuple[MenuRow, ...] = (
    MenuRow(
        "abba",
        "ABBA project (.abba)",
        "Opens in ABBA (Fiji) with File > Load State, with each section's placement and warp.",
        "adjust",
        "Each warp becomes landmark pairs; a large brain can take a minute.",
    ),
    MenuRow(
        "quicknii",
        "QuickNII (.json)",
        "Opens in QuickNII with each section's placement, without its warp.",
        "adjust",
    ),
    MenuRow(
        "visualign",
        "VisuAlign (.json)",
        "Opens in VisuAlign with each section's placement, its warp as markers to move.",
        "adjust",
    ),
    MenuRow(
        "qupath",
        "QuPath project (.qpproj)",
        "Opens in QuPath with ABBA's extension: Extensions > ABBA > Load Atlas Annotations "
        "into Open Image puts each section's atlas regions on it.",
        "analyse",
        "Each warp becomes a spline for the atlas coordinates; a large brain can take a minute.",
    ),
    MenuRow(
        "fiji",
        "Fiji ROI sets (.zip)",
        "Opens in Fiji: open a section's image, then drag its .zip onto Fiji for its atlas "
        "regions as ROIs.",
        "analyse",
    ),
    MenuRow(
        "napari",
        "napari OME-Zarr (.ome.zarr)",
        "Opens in napari with the napari-ome-zarr plugin: each section's image with its "
        "atlas regions as a label layer.",
        "analyse",
    ),
    MenuRow(
        "pynutil",
        "PyNutil (visualign.json)",
        "Opens in PyNutil with your cell segmentations to count cells per region, warps included.",
        "analyse",
    ),
    MenuRow(
        "dmc_brainmap",
        "DMC-BrainMap (folder)",
        "Opens in DMC-BrainMap (napari) to count cells per region, with each section's "
        "placement but not its warp.",
        "analyse",
    ),
    MenuRow(
        "viewer",
        "Run viewer (.zip)",
        "Opens in the LangSlice run viewer: each section deep-zoomable under its atlas "
        "borders, its warp included.",
        "analyse",
        "Every section's image is written at full resolution; a big slide takes minutes.",
    ),
    MenuRow(
        "maps",
        "Region maps (.tif)",
        "Each section's atlas region and atlas coordinates per pixel as TIFF files, for "
        "Python or any other program.",
        "analyse",
    ),
)
GROUPS: dict[Group, str] = {
    "adjust": "Adjust the registration by hand",
    "analyse": "Analyse",
}
"""The window's Export panel's groups, in its order, each with its heading."""


def is_format(name: str) -> TypeGuard[Format]:
    """Whether *name* is one of :data:`FORMATS`."""
    return name in FORMATS


def export(
    job: Job,
    workspace: Workspace,
    fmt: str,
    *,
    progress: Progress = quiet,
    sections: Sequence[str] = (),
    full_resolution: bool = False,
    compare: Sequence[str] = (),
) -> Written:
    """Write *job*'s registration in the format *fmt* from the stack as it stands; *sections*
    (names, every section when empty) limits the per-section formats, *full_resolution* puts
    the maps on the files' own pixels and *compare* adds other jobs' borders to the run viewer;
    *progress* is called ``(done, total)`` as a format that writes its sections one by one goes.

    Refused for an unknown format or section name, and the format's refusals.
    """
    if not is_format(fmt):
        raise RefusedError(f"LangSlice cannot export {fmt!r}; the formats: {', '.join(FORMATS)}")
    started = time.perf_counter()
    stack = placed(job, workspace, progress)
    ids = tuple(record.id for record in named_sections(stack.state, sections))
    match fmt:
        case "abba":
            from langslice.job.exports.abba import write_abba

            written = write_abba(stack)
        case "quicknii" | "visualign" | "pynutil":
            from langslice.job.exports.quint import write_quint

            written = write_quint(stack, "quicknii" if fmt == "quicknii" else "visualign")
        case "qupath":
            from langslice.job.exports.qupath import write_qupath

            written = write_qupath(stack, ids)
        case "fiji":
            from langslice.job.exports.fiji import write_fiji

            written = write_fiji(stack, ids)
        case "napari":
            from langslice.job.exports.napari import write_napari

            written = write_napari(stack, ids)
        case "dmc_brainmap":
            from langslice.job.exports.dmc_brainmap import write_dmc_brainmap

            written = write_dmc_brainmap(stack)
        case "viewer":
            from langslice.job.exports.viewer import write_viewer

            written = write_viewer(stack, ids, compare)
        case "maps":
            from langslice.job.exports.public_files import write_maps

            written = write_maps(stack, ids, full_resolution)
        case "registration":
            from langslice.job.exports.public_files import write_registration

            written = write_registration(stack)
    return replace(written, seconds=time.perf_counter() - started)


def write_stack(job: Job, workspace: Workspace) -> list[Written]:
    """What ``submit`` writes of the stack: the QUINT files with their images (none when no
    section is placed) and ``registration.json``."""
    written: list[Written] = []
    with contextlib.suppress(RefusedError):
        written.append(export(job, workspace, "quicknii"))
    written.append(export(job, workspace, "registration"))
    return written


def section_maps(
    job: Job, workspace: Workspace, section: str, *, full_resolution: bool = False
) -> SectionMaps:
    """One section's maps in memory, from the stack as it stands; refused for a name that is no
    section's."""
    from langslice.job.exports.public_files import section_maps as maps_of

    stack = placed(job, workspace)
    return maps_of(stack, named_section(stack.state, section), full_resolution=full_resolution)
