"""The agent's focus: the sections the viewer shows it working on."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from langslice.job.folder.events import ScriptWrite, ToolEnd, ToolStart, WorkStart
from langslice.verbs.events import TOOL_NAMES, WRITING_TOOLS

FOLLOWED_READS = frozenset({"look", "zoom"})


@dataclass(frozen=True)
class Batch:
    """When followed reads belong to one turn of the agent.

    A door runs the calls of one turn back to back, within a second of each other; a new turn waits
    for the model to read and answer.
    """

    gap_s: float = 1.0


BATCH = Batch()

SCRIPT_WRITE = "script_write"


@dataclass(frozen=True)
class Writes:
    """How a script's writes move the focus.

    A script that writes its sections one by one (a warp loop) writes them within *gap_s* of each
    other: those writes join, and the focus keeps the latest *kept* of them (a single write keeps
    every section it named).
    """

    gap_s: float = 6.0
    kept: int = 6


WRITES = Writes()


@dataclass(frozen=True)
class Focus:
    """The sections the agent works on, and the call that named them (at first: every section, no
    call)."""

    sections: tuple[str, ...]
    tool: str | None = None
    call: str | None = None
    at: str | None = None


def is_followed(name: str) -> bool:
    """Tell whether a tool's calls move the viewer's focus: a look, a write, or a call of a tool
    this version has not got."""
    return name not in TOOL_NAMES or name in FOLLOWED_READS or name in WRITING_TOOLS


def started_focus(event: ToolStart) -> Focus | None:
    """The focus a ``tool_start`` event sets: the call's target sections, in order and without
    repeats, with its tool, ``execution_id`` and start; None when not followed or none named."""
    if not is_followed(event.name) or not event.target_ids:
        return None
    sections = tuple(dict.fromkeys(event.target_ids))
    return Focus(sections, event.name, event.execution_id or None, event.at or None)


def shown_focus(event: ToolEnd, section_ids: Sequence[str]) -> Focus | None:
    """The focus a followed read sets when it ends having named no section, or None: the
    sections its pictures show."""
    if not is_followed(event.name) or event.target_ids:
        return None
    by_stem = {PurePosixPath(sid).stem: sid for sid in section_ids}
    shown: list[str] = []
    for view in event.views:
        parts = PurePosixPath(view.replace("\\", "/")).parts
        if len(parts) > 2 and parts[0] == "sections" and parts[1] in by_stem:
            shown.append(by_stem[parts[1]])
    if not shown:
        return None
    return Focus(
        tuple(dict.fromkeys(shown)), event.name, event.execution_id or None, event.at or None
    )


def joined(before: Focus | None, new: Focus, gap_s: float | None) -> Focus:
    """The focus after *new*, joined to a batch of reads.

    *gap_s* is the seconds since the latest followed read ended, or None. Returns *before*'s
    sections then *new*'s, without repeats, when both come from followed reads within
    :attr:`Batch.gap_s`; *new* otherwise.
    """
    batched = (
        before is not None
        and before.tool in FOLLOWED_READS
        and new.tool in FOLLOWED_READS
        and gap_s is not None
        and gap_s <= BATCH.gap_s
    )
    if not batched or before is None:
        return new
    return Focus(
        tuple(dict.fromkeys(before.sections + new.sections)), new.tool, new.call, before.at
    )


def written_focus(
    event: ScriptWrite | WorkStart, before: Focus | None, gap_s: float | None
) -> Focus | None:
    """The focus a ``script_write`` or ``work_start`` line sets: the sections it names; a script's
    write within :attr:`Writes.gap_s` (*gap_s*) of the same process's previous write joins it.
    None when it names no section."""
    sections = tuple(dict.fromkeys(event.sections))
    if not sections:
        return None
    call_id = event.call or None
    follows = (
        event.kind == SCRIPT_WRITE
        and before is not None
        and before.tool == SCRIPT_WRITE
        and _process(before.call) == _process(call_id)
        and gap_s is not None
        and gap_s <= WRITES.gap_s
    )
    if follows and before is not None:
        sections = tuple(dict.fromkeys(before.sections + sections))[
            -max(WRITES.kept, len(sections)) :
        ]
    return Focus(sections, event.kind, call_id, event.at or None)


def _process(call: str | None) -> str | None:
    """The process a script's write came from: its call id without the write's number
    (``script-<pid>-<n>`` is ``script-<pid>``), since each outermost write is a call of its own."""
    if call is None:
        return None
    head, _sep, tail = call.rpartition("-")
    return head if head and tail.isdigit() else call
