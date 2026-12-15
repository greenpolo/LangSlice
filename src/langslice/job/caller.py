"""Which call a script context is in, and what a script's writes are recorded as."""

from __future__ import annotations

import os
import sys
from typing import Any

SCRIPT_CALLER = "script"


def script_provenance(call: str, note: str, meta: Any) -> dict[str, Any]:
    """What a deformation record keeps of the script that wrote it: ``script``
    (call, note, meta, and ``argv0``, the running script's path as started)."""
    return {
        "script": {
            "call": call,
            "note": note,
            "meta": meta,
            "argv0": str(sys.argv[0]) if sys.argv else "",
        }
    }


class Call:
    """One call of a context: its id and its write bookkeeping.

    The parts of a context that record the call's id or write share one
    :class:`Call`. ``depth`` counts the nested ``writing()`` blocks open. A script's call is
    numbered: its id changes to ``script-<pid>-<n>`` when a write or a
    proposal begins and stays until the outermost write ends.

    Parameters
    ----------
    call_id
        The call's id, which the layers and records it makes keep.
    """

    def __init__(self, call_id: str) -> None:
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
