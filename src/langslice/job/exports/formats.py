"""Every format a job's registration is written in, and the one call that writes one."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, get_args

from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.refusal import RefusedError
from langslice.core.stack.stack import named_section, named_sections
from langslice.job.exports.abba import write_abba
from langslice.job.exports.dmc_brainmap import write_dmc_brainmap
from langslice.job.exports.maps import SectionMaps, write_maps
from langslice.job.exports.maps import section_maps as section_maps_of
from langslice.job.exports.napari import write_napari
from langslice.job.exports.outlines import write_fiji
from langslice.job.exports.placed import Progress, Written, placed, quiet
from langslice.job.exports.quint import write_quint
from langslice.job.exports.qupath import write_qupath
from langslice.job.exports.registration import write_registration
from langslice.job.exports.viewer import write_viewer

if TYPE_CHECKING:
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
    """One format as the window's Export panel lists it; ``slow`` is said while one that takes
    minutes is written."""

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
"""The Export panel's groups, in order, with their headings."""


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
    """Write *job*'s registration as *fmt* from the stack as it stands (see
    ``JobHandle.export``); refused for an unknown format or section, and by the format."""
    started = time.perf_counter()
    stack = placed(job, workspace, progress)
    ids = tuple(record.id for record in named_sections(stack.state, sections))
    match fmt:
        case "abba":
            written = write_abba(stack)
        case "quicknii" | "visualign" | "pynutil":
            written = write_quint(stack, "quicknii" if fmt == "quicknii" else "visualign")
        case "qupath":
            written = write_qupath(stack, ids)
        case "fiji":
            written = write_fiji(stack, ids)
        case "napari":
            written = write_napari(stack, ids)
        case "dmc_brainmap":
            written = write_dmc_brainmap(stack)
        case "viewer":
            written = write_viewer(stack, ids, compare)
        case "maps":
            written = write_maps(stack, ids, full_resolution=full_resolution)
        case "registration":
            written = write_registration(stack)
        case _:
            raise RefusedError(
                f"LangSlice cannot export {fmt!r}; the formats: {', '.join(FORMATS)}"
            )
    return replace(written, seconds=time.perf_counter() - started)


def write_stack(job: Job, workspace: Workspace) -> list[Written]:
    """What ``submit`` writes: the QUINT files and images (none when no section is placed) and
    ``registration.json``."""
    written: list[Written] = []
    with contextlib.suppress(RefusedError):
        written.append(export(job, workspace, "quicknii"))
    written.append(export(job, workspace, "registration"))
    return written


def section_maps(
    job: Job, workspace: Workspace, section: str, *, full_resolution: bool = False
) -> SectionMaps:
    """One section's maps in memory, from the stack as it stands; refused for an unknown name."""
    stack = placed(job, workspace)
    record = named_section(stack.state, section)
    problem = placement_problem(stack.state, record)
    if problem is not None:
        raise ValueError(f"{record.id}: {problem}")
    frame = section_frame(stack.state, stack.workspace, record)
    return section_maps_of(frame, stack.warp(record), full_resolution=full_resolution)
