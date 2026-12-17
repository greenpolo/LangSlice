"""Every format a job's registration is written in: :data:`EXPORTERS`."""

from __future__ import annotations

import dataclasses
from typing import Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.exports.abba import Abba
from langslice.job.exports.dmc_brainmap import DmcBrainmap
from langslice.job.exports.exporter import Exporter, ExportGroup
from langslice.job.exports.fiji import Fiji
from langslice.job.exports.napari import Napari
from langslice.job.exports.public_files import Maps, Registration
from langslice.job.exports.quint import Quint
from langslice.job.exports.qupath import QuPath
from langslice.job.exports.viewer import Viewer

EXPORTERS: tuple[Exporter, ...] = (
    Abba(
        "abba",
        "ABBA project (.abba)",
        "Opens in ABBA (Fiji) with File > Load State, with each section's placement and warp.",
        slow="Each warp becomes landmark pairs; a large brain can take a minute.",
    ),
    Quint(
        "quicknii",
        "QuickNII (.json)",
        "Opens in QuickNII with each section's placement, without its warp.",
    ),
    Quint(
        "visualign",
        "VisuAlign (.json)",
        "Opens in VisuAlign with each section's placement, its warp as markers to move.",
    ),
    QuPath(),
    Fiji(),
    Napari(),
    Quint(
        "pynutil",
        "PyNutil (visualign.json)",
        "Opens in PyNutil with your cell segmentations to count cells per region, warps included.",
        group=ExportGroup.ANALYSE,
        opens="visualign",
    ),
    DmcBrainmap(),
    Viewer(),
    Maps(),
    Registration(),
)
GROUPS: dict[ExportGroup, str] = {
    ExportGroup.ADJUST: "Adjust the registration by hand",
    ExportGroup.ANALYSE: "Analyse",
}
"""The window's Export panel's groups, in its order, each with its heading."""
STACK_FORMATS = ("quicknii", "registration")
"""What ``submit`` and ``export_maps`` write of the stack: both QUINT files
with their images, ``registration.json`` and the layers' copy."""
LISTED_IN_REGISTRATION = frozenset({"quicknii", "visualign", "pynutil", "maps"})
"""The formats whose files ``registration.json`` lists or describes (its
``exports`` and each section's maps): writing one of them alone writes
``registration.json`` again."""


def exporter(name: str, **options: Any) -> Exporter:
    """The exporter *name* with *options* (its own fields) set.

    ``BAD_ARGUMENT`` for a name that is no format, or an option the format does not take.
    """
    found = next((item for item in EXPORTERS if item.name == name), None)
    if found is None:
        names = ", ".join(item.name for item in EXPORTERS)
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"LangSlice cannot export {name!r}; the formats: {names}"
        )
    if not options:
        return found
    assert dataclasses.is_dataclass(found) and not isinstance(found, type)
    fixed = {"name", "label", "about", "group", "slow", "opens"}
    known = {item.name for item in dataclasses.fields(found)} - fixed
    unknown = sorted(set(options) - known)
    if unknown:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{name} takes {', '.join(sorted(known)) or 'no options'}, not {', '.join(unknown)}",
        )
    return dataclasses.replace(found, **options)
