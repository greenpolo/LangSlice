"""Every format a job's registration is written in: :data:`EXPORTERS`.

The one list. The window's Export menu offers the exporters whose ``menu``
is set; ``export_maps`` writes ``maps``, :data:`STACK_FORMATS` and so the
files ``submit`` writes; a script calls any one by name
(``job.export(name, ...)``), and the agent CLI's ``export-maps`` is the
``export_maps`` verb. :func:`exporter` gives one with its options set.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.exports.abba import Abba
from langslice.job.exports.dmc_brainmap import DmcBrainmap
from langslice.job.exports.exporter import Exporter
from langslice.job.exports.public_files import Maps, Registration
from langslice.job.exports.quint import Quint

EXPORTERS: tuple[Exporter, ...] = (
    Abba(
        "abba",
        "ABBA project (.abba)",
        "Open in ABBA with File > Load State: each section with its affine and its warp.",
        slow="Each warp becomes landmark pairs; this can take a few minutes.",
    ),
    Abba(
        "abba_linear",
        "ABBA project, linear only (.abba)",
        "Open in ABBA with File > Load State: each section with its affine, no warp.",
        warps=False,
    ),
    Quint("quicknii", "QuickNII (.json)", "The linear placement of each section, with its image."),
    Quint("visualign", "VisuAlign (.json)", "The placement and each warp as VisuAlign markers."),
    DmcBrainmap(),
    Maps(),
    Registration(),
)
STACK_FORMATS = ("quicknii", "registration")
"""What ``submit`` and ``export_maps`` write of the stack: both QUINT files
with their images, ``registration.json`` and the layers' copy."""
LISTED_IN_REGISTRATION = frozenset({"quicknii", "visualign", "maps"})
"""The formats whose files ``registration.json`` lists or describes (its
``exports`` and each section's maps): writing one of them alone writes
``registration.json`` again."""


def exporter(name: str, **options: Any) -> Exporter:
    """The exporter *name* with *options* (its own fields) set.

    Raises
    ------
    RefusedError
        ``BAD_ARGUMENT`` for a name that is no format, or an option the
        format does not take.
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
    fixed = {"name", "label", "about", "menu", "slow"}
    known = {item.name for item in dataclasses.fields(found)} - fixed
    unknown = sorted(set(options) - known)
    if unknown:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{name} takes {', '.join(sorted(known)) or 'no options'}, not {', '.join(unknown)}",
        )
    return dataclasses.replace(found, **options)
