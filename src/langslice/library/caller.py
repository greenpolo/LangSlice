"""Who a script context works for and which call it is."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

SCRIPT_CALLER = "script"


@dataclass(frozen=True)
class Caller:
    """Who a :class:`ToolContext` works for: a script.

    ``name`` names it where a layer records its maker (``script``); ``label``
    is what its writes are recorded as (a transform's ``kind``, a
    deformation's ``method`` and engine). A script is in no tool call, so its
    reads sync first and its placement writes drop the deformations they made
    stale themselves (in the same undo step)."""

    name: str
    label: str

    @classmethod
    def script(cls) -> Caller:
        """A script's ``job.context``, recorded as ``script``."""
        return cls(name=SCRIPT_CALLER, label=SCRIPT_CALLER)

    def provenance(self, call: str, note: str, meta: Any) -> dict[str, Any]:
        """What a deformation record keeps of the caller that wrote it:
        ``script`` (call, note, meta, and ``argv0``, the running script's path
        as started)."""
        import sys

        return {
            "script": {
                "call": call,
                "note": note,
                "meta": meta,
                "argv0": str(sys.argv[0]) if sys.argv else "",
            }
        }


class Call:
    """One call of a context: who it works for, its id and its write bookkeeping.

    The parts of a context that record the call's id or write share one
    :class:`Call`. ``depth`` counts the nested ``writing()`` blocks open. A script's call is
    numbered: its id changes to ``script-<pid>-<n>`` when a write or a
    proposal begins and stays until the outermost write ends.

    Parameters
    ----------
    caller
        Who the call works for.
    call_id
        The call's id, which the layers and records it makes keep.
    """

    def __init__(self, caller: Caller, call_id: str) -> None:
        self.caller = caller
        self.id = call_id
        self.depth = 0
        self._count = 0
        self._pending = False

    def begin(self) -> None:
        """Number a script's call when it is not numbered yet."""
        if self.depth == 0 and not self._pending:
            self._count += 1
            self.id = f"{SCRIPT_CALLER}-{os.getpid()}-{self._count}"
            self._pending = True

    def settle(self) -> None:
        """Let the next write of a script start a call of its own."""
        self._pending = False
