"""A script's run in the job's event log: its start with its source, and its end.

The window shows the script an agent runs while it runs. A script opens its job through the
script door, which logs ``script_start`` (the file, the process and the file's text as it was
when the job opened); the process logs ``script_end`` (whether an uncaught exception ended
it) when it exits. A process killed before it can log its end is found ended by the window,
which checks that the process is gone.
"""

from __future__ import annotations

import atexit
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType

from langslice.job.folder.events import ScriptEnd, ScriptStart
from langslice.job.folder.layout import JobLayout

SOURCE_MAX = 32_000
SCRIPT_SUFFIX = ".py"

ExceptHook = Callable[[type[BaseException], BaseException, TracebackType | None], object]


@dataclass
class _ScriptRun:
    """This process's script run: the job folders it logged its start in, whether an
    uncaught exception ended it, and the exception hook it found."""

    layouts: dict[Path, JobLayout] = field(default_factory=dict)
    failed: bool = False
    previous: ExceptHook | None = None

    def note_failure(
        self, kind: type[BaseException], value: BaseException, trace: TracebackType | None
    ) -> None:
        """Remember that an uncaught exception ends the script, then report it as before."""
        self.failed = True
        if self.previous is not None:
            self.previous(kind, value, trace)

    def log_ends(self) -> None:
        """Log ``script_end`` in every job folder this process logged its start in."""
        for layout in self.layouts.values():
            layout.log(ScriptEnd(pid=os.getpid(), failed=self.failed))


_RUN = _ScriptRun()


def running_script() -> Path | None:
    """The Python file this process runs as a script, None for another process (``-c``,
    ``-m``, an interpreter, a program). A module run with ``-m`` (``python -m langslice gui``,
    whose export opens the job too) names its ``__main__.py`` in ``sys.argv[0]`` and is no
    script: its ``__main__`` module was found by import, and so has a spec."""
    named = sys.argv[0] if sys.argv else ""
    if not named.endswith(SCRIPT_SUFFIX):
        return None
    if getattr(sys.modules.get("__main__"), "__spec__", None) is not None:
        return None
    path = Path(os.path.abspath(named))
    return path if path.is_file() else None


def log_script_start(layout: JobLayout) -> None:
    """Log the running script's start in *layout*'s events, once per job folder, and its end
    when the process exits; nothing when the process runs no script file."""
    script = running_script()
    if script is None or layout.folder in _RUN.layouts:
        return
    try:
        source = script.read_text(encoding="utf-8", errors="replace")
    except OSError:
        source = ""
    layout.log(
        ScriptStart(
            script=str(script),
            pid=os.getpid(),
            source=source[:SOURCE_MAX],
            cut=len(source) > SOURCE_MAX,
        )
    )
    if not _RUN.layouts:
        _RUN.previous = sys.excepthook
        sys.excepthook = _RUN.note_failure
        atexit.register(_RUN.log_ends)
    _RUN.layouts[layout.folder] = layout
