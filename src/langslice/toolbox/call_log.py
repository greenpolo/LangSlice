"""What a door records of a call that is not a toolbox call: the call log.

Every tool call on every door is a ``tool_start`` / ``tool_end`` pair in the
job folder's ``logs/events.jsonl`` (:class:`langslice.tools.events.EventLog`).
A command of the agent CLI, and a script the agent runs, is one ``call`` line
there too (:func:`log_call`): the door, the ``tool`` (the verb), its ``args``
as given, its ``outcome`` (the envelope's: ``ok``, ``exit``, the error's
``error`` code and ``message``, ``warnings``, ``seconds``, ``artifacts``) and
``reply``, the call's whole envelope as it was printed, kept in
``logs/calls/<n>_<verb>.json`` (:func:`save_reply`).

The agent CLI's opt-in trace (:class:`HostTrace`, :func:`cli_trace`: one
JSONL file per job folder in ``LANGSLICE_TRACE_DIR``, images as descriptors)
is written by ``langslice job`` alone.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from langslice.job.folder.layout import JobLayout

logger = logging.getLogger(__name__)

TRACE_DIR_ENV = "LANGSLICE_TRACE_DIR"

REPLIES_DIR = "calls"


class HostTrace:
    """JSONL record of what the agent CLI's host was shown and what it called,
    in the file *name* of *trace_dir*. Images are descriptors, never bytes."""

    def __init__(self, trace_dir: str | Path, name: str) -> None:
        self.path = Path(trace_dir) / name

    def write(self, kind: str, **fields: Any) -> None:
        record = {"kind": kind, **fields, "at": datetime.now().isoformat(timespec="seconds")}
        _append(self.path, record)


def cli_trace(job_folder: str | Path, trace_dir: str | None) -> HostTrace | None:
    """The agent CLI's trace of the job in *job_folder* (one file per job
    folder in *trace_dir*, the value of :data:`TRACE_DIR_ENV`), or None."""
    if not trace_dir:
        return None
    folder = Path(job_folder)
    digest = hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:8]
    images = folder.parent.name if folder.name == "langslice" else folder.name
    return HostTrace(trace_dir, f"cli_{images or 'stack'}_{digest}.jsonl")


def log_call(logs_folder: Path, record: dict[str, Any], *, door: str = "cli") -> None:
    """Write one call of *door* as a ``call`` line of ``logs/events.jsonl``
    (never raises). *record* is the call as the agent CLI words it: ``verb``,
    ``arguments``, ``reply`` and the rest its outcome."""
    outcome = dict(record)
    tool = outcome.pop("verb", None)
    args = outcome.pop("arguments", [])
    reply = outcome.pop("reply", None)
    JobLayout(Path(logs_folder).parent).log_event(
        "call",
        door=door,
        tool=tool,
        args=args,
        **({"outcome": outcome} if outcome else {}),
        **({"reply": reply} if reply else {}),
    )


def save_reply(logs_folder: Path, verb: str, text: str) -> Path | None:
    """Keep one agent-CLI call's envelope, *text* as printed, as
    ``logs/calls/<n>_<verb>.json`` (``n`` the next free number, six digits;
    a number another process took first moves this one to the next). The
    path, or None when it could not be written (never raises)."""
    folder = Path(logs_folder) / REPLIES_DIR
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in verb) or "call"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        number = sum(1 for _ in folder.iterdir()) + 1
        for _attempt in range(1000):
            path = folder / f"{number:06d}_{safe}.json"
            try:
                with path.open("x", encoding="utf-8", newline="\n") as handle:
                    handle.write(text + "\n")
                return path
            except FileExistsError:
                number += 1
    except Exception:
        logger.warning("Could not keep the reply of %s in %s", verb, folder, exc_info=True)
    return None


def _append(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
    except Exception:
        logger.warning("Could not write a record to %s", path, exc_info=True)


__all__ = [
    "REPLIES_DIR",
    "TRACE_DIR_ENV",
    "HostTrace",
    "cli_trace",
    "log_call",
    "save_reply",
]
