"""The regions a fit is restricted to, and the box its picture zooms to.

:func:`region_entries` resolves what the caller named (acronyms, ids,
``"<acronym>:left"`` for one side) to the atlas's entries;
:func:`region_box` is their box on the section and :func:`zoom_window` the
window a picture zooms to when the box is small enough to gain from it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from langslice.core.atlas.regions import RegionSet, has_sides
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.damage import normalized_entries

if TYPE_CHECKING:
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace


logger = logging.getLogger(__name__)


def region_entries(workspace: Workspace, state: Stack, entries: Any) -> tuple[str, ...]:
    """*entries* (region acronyms, names or ids, ``"<acronym>:left"`` for one
    side) checked against the atlas and normalized. Refused: ``BAD_ARGUMENT``
    (not a list of names, or a side that does not exist), ``NOT_FOUND``,
    ``PRECONDITION`` (a side on a sagittal stack)."""
    if isinstance(entries, str) or not isinstance(entries, (list, tuple)):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message="restrict_to is a list of atlas regions.",
        )
    try:
        items = cast("Sequence[object]", entries)
        names = normalized_entries(str(entry) for entry in items)
    except ValueError as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message=str(exc)) from exc
    if names:
        RegionSet.of(workspace.atlas, names)
        if state.plane == "sagittal" and has_sides(names):
            raise RefusedError(
                RefusalCode.PRECONDITION,
                message="A sagittal section lies within one "
                "hemisphere, so a region cannot be limited to one side.",
            )
    return tuple(names)
