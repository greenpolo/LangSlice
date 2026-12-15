"""The agent's focus: the sections the viewer shows it working on."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from langslice.core.jsonable import JsonObject
from langslice.job.settings.tool_table import TOOLS

FOLLOWED_READS = frozenset({"look", "zoom"})
_KIND_MOVES = {"read": False, "write": True}


@dataclass(frozen=True)
class Batch:
    """When followed reads belong to one turn of the agent.

    A door runs the calls of one turn back to back, within a second of each other; a new turn waits
    for the model to read and answer.
    """

    gap_s: float = 1.0


BATCH = Batch()


@dataclass(frozen=True)
class Focus:
    """The sections the agent works on, and the call that named them (at first: every section, no
    call)."""

    sections: tuple[str, ...]
    tool: str | None = None
    call: str | None = None
    at: str | None = None


def is_followed(name: str) -> bool:
    """Tell whether a tool's calls move the viewer's focus."""
    tool = TOOLS.get(name)
    if tool is None:
        return True
    return name in FOLLOWED_READS or _KIND_MOVES[tool.kind]


def started_focus(record: JsonObject) -> Focus | None:
    """The focus a ``tool_start`` event sets: the call's target sections, in order and without
    repeats, with its tool, ``execution_id`` and start; None when not followed or none named."""
    name = record.get("name")
    targets = record.get("target_ids")
    if not isinstance(name, str) or not is_followed(name):
        return None
    if not isinstance(targets, list) or not targets:
        return None
    sections = tuple(dict.fromkeys(str(target) for target in targets))
    call = record.get("execution_id")
    at = record.get("at")
    call_id = None if call is None else str(call)
    started = at if isinstance(at, str) else None
    return Focus(sections, name, call_id, started)


def shown_focus(record: JsonObject, section_ids: Sequence[str]) -> Focus | None:
    """The focus a followed read sets when it ends having named no section, or None.

    A ``zoom`` names an earlier picture; the sections its new pictures show are the ones looked at.
    """
    name = record.get("name")
    if not isinstance(name, str) or not is_followed(name) or record.get("target_ids"):
        return None
    views = record.get("views")
    if not isinstance(views, list):
        return None
    by_stem = {PurePosixPath(sid).stem: sid for sid in section_ids}
    shown: list[str] = []
    for view in views:
        parts = PurePosixPath(str(view).replace("\\", "/")).parts
        if len(parts) > 2 and parts[0] == "sections" and parts[1] in by_stem:
            shown.append(by_stem[parts[1]])
    if not shown:
        return None
    call = record.get("execution_id")
    at = record.get("at")
    return Focus(
        tuple(dict.fromkeys(shown)),
        name,
        None if call is None else str(call),
        at if isinstance(at, str) else None,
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
