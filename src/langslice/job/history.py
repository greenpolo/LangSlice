"""A section's history: the registrations written to it, oldest first."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Registration:
    """One registration a section held.

    Attributes
    ----------
    id
        The section's filename.
    number
        Its number in the section's history, from 1.
    by
        The tool that wrote it (``script`` for a script's write).
    at
        When it was written; empty for one LangSlice found.
    transform, deformation
        Its in-plane transform and deformation as ``status`` names them; empty when none.
    held
        Whether the section holds it now.
    not_here
        Why it cannot be put back as the section stands; empty when it can.
    pictures
        The numbers of the pictures its write saved (``zoom`` takes them).
    """

    id: str
    number: int
    by: str
    at: str = ""
    transform: dict[str, Any] = field(default_factory=dict[str, Any])
    deformation: dict[str, Any] = field(default_factory=dict[str, Any])
    held: bool = False
    not_here: str = ""
    pictures: tuple[int, ...] = ()


def previous(entries: tuple[Registration, ...]) -> Registration | None:
    """The entry before the one held: what ``section.undo()`` writes."""
    held = [at for at, entry in enumerate(entries) if entry.held]
    if not held or held[0] == 0:
        return None
    return entries[held[0] - 1]
