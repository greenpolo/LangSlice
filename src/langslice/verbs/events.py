"""The events of a tool call: ``tool_start`` and ``tool_end``."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.core.stack.stack import Stack
from langslice.job.job import Job

logger = logging.getLogger(__name__)

LiveCallback = Callable[[dict[str, Any]], None]

_STACK_TOOLS = frozenset({"status", "submit"})
EVENT_ARGS_BYTES = 2048
_HIDDEN_KEYS = frozenset({TOOL_MEDIA_PARTS_KEY, "thought_signature", "encrypted_content"})


def plain(value: object) -> object:
    """Copy JSON content without object reprs, media bytes or secrets; other content is
    ``<non-text content>``.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        items = cast("dict[object, object]", value).items()
        return {
            key: plain(item)
            for key, item in items
            if isinstance(key, str) and key not in _HIDDEN_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in cast("Sequence[object]", value)]
    return "<non-text content>"


def call_id(context: object) -> str | None:
    """The framework's ``function_call_id`` from ADK's *context*, None at a door without one."""
    identifier: object = getattr(context, "function_call_id", None)
    return identifier if isinstance(identifier, str) else None


def reply_status(reply: object) -> object:
    if not isinstance(reply, dict):
        return None
    return cast("dict[object, object]", reply).get("status")


def target_ids(state: Stack, name: str, args: Mapping[str, object]) -> list[str]:
    """The filenames of the sections a call names, each once (every section for a call on the
    whole stack), resolved before a tool can reorder the stack.
    """
    every = [record.id for record in state.in_order()]
    sections = args.get("sections")
    if name in _STACK_TOOLS:
        return every
    if name == "make_image" and not sections:
        return every
    if name == "look" and not sections and args.get("mode") != "atlas":
        return every
    refs: list[object] = []
    if isinstance(sections, (list, tuple)):
        for entry in cast("Sequence[object]", sections):
            ref = entry
            if isinstance(entry, dict):
                ref = cast("dict[str, object]", entry).get("id", "")
            refs.append(ref)
    for key in ("section", "id"):
        if args.get(key) not in (None, ""):
            refs.append(args[key])
    refs.extend(cast("Sequence[object]", args.get("slices") or []))
    targets: list[str] = []
    for ref in refs:
        record = state.resolve(ref)
        if record is not None and record.id not in targets:
            targets.append(record.id)
    return targets


def event_args(arguments: object) -> dict[str, object]:
    """A call's arguments for one event line: as given within :data:`EVENT_ARGS_BYTES`, else their
    JSON cut to it with ``args_truncated``.
    """
    data = json.dumps(arguments, default=str, ensure_ascii=False)
    encoded = data.encode("utf-8")
    if len(encoded) <= EVENT_ARGS_BYTES:
        return {"args": arguments}
    cut = encoded[:EVENT_ARGS_BYTES].decode("utf-8", "ignore")
    return {"args": cut, "args_truncated": True}


@dataclass(frozen=True)
class EventLog:
    """The job folder's observer: one ``logs/events.jsonl`` line per event.

    A line holds ``name``, ``execution_id``, ``door``, ``target_ids`` and ``args``;
    ``tool_end`` adds ``step`` (the undo history's depth after the call), ``views`` (relative to
    the job folder), ``failed`` and ``status`` (``ok`` when the reply has none). Never the reply
    or picture bytes. A job that writes nothing logs nothing.
    """

    job: Job
    door: str

    def __call__(self, event: dict[str, Any]) -> None:
        """Write *event* as one line of the event log."""
        job = self.job
        if not job.persist:
            return
        kind = str(event.get("kind"))
        fields: dict[str, Any] = {
            "name": event.get("name"),
            "execution_id": event.get("execution_id"),
            "door": self.door,
            "target_ids": list(event.get("target_ids") or []),
            **event_args(event.get("args") or {}),
        }
        if kind == "tool_end":
            status = reply_status(event.get("response"))
            views = cast("list[str]", event.get("views") or [])
            fields.update(
                step=job.journal.last_step,
                views=[job.layout.relative(path) for path in views],
                failed=bool(event.get("failed")),
                status="ok" if status is None else str(status),
            )
        job.layout.log_event(kind, **fields)
