"""What a door records of a call that is not a toolbox call: the call log."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langslice.job.folder.layout import JobLayout

logger = logging.getLogger(__name__)

REPLIES_DIR = "replies"


def log_call(
    layout: JobLayout,
    tool: str,
    args: Sequence[str],
    *,
    door: str = "cli",
    outcome: Mapping[str, Any] | None = None,
    reply: str | None = None,
) -> None:
    """Write one call of *door* as a ``call`` line of ``logs/events.jsonl`` (never raises).

    *layout* is the job folder, *outcome* holds ``exit`` and ``seconds`` at least, *reply* the
    kept envelope relative to the job folder (:func:`save_reply`).
    """
    layout.log_event(
        "call",
        door=door,
        tool=tool,
        args=list(args),
        **({"outcome": dict(outcome)} if outcome else {}),
        **({"reply": reply} if reply else {}),
    )


def save_reply(layout: JobLayout, verb: str, text: str) -> Path | None:
    """Keep one call's reply *text* as ``logs/replies/<n>_<verb>.json`` (n the next free six-digit
    number); the path, or None when it could not be written (never raises).
    """
    folder = layout.logs_dir / REPLIES_DIR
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
    except OSError:
        logger.warning("Could not keep the reply of %s in %s", verb, folder, exc_info=True)
    return None
