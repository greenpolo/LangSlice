"""The built-in agent's ``python`` tool: a script of its own, run against the job.

The agent has no shell, so this tool is its way into the library, as a coding
agent's shell is: the code is saved as ``scripts/agent_<n>.py`` in the job
folder and run there by the Python LangSlice runs in, which imports
LangSlice and every package it is installed with. The script opens the job
with ``langslice.open_job`` and writes through it; the agent's own tools read
what it wrote at their next call (:meth:`langslice.job.job.Job.sync`). The
reply holds the exit code, the end of the script's output, and every picture
the script saved (``job.pictures.show``), as images.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.job.folder.layout import JobLayout
from langslice.job.pictures import PICTURE_FILE, ViewStore
from langslice.toolbox.call_log import log_call


@dataclass(frozen=True)
class ScriptRun:
    """How a script runs and what of it comes back.

    ``output_chars`` is how much of the end of the script's printed output
    (stdout and stderr together) the reply holds; the whole of it stays in
    ``logs/scripts/<script>.log``. ``timeout_s`` is the default time a script
    may run before it is stopped; the agent gives its own per call.
    """

    output_chars: int = 20_000
    timeout_s: float = 3600.0
    prefix: str = "agent_"


SCRIPT_RUN = ScriptRun()
SCRIPT_TOOL = "python"


def python_tool(layout: JobLayout) -> Callable[..., dict[str, Any]]:
    """The ``python`` tool over the job in *layout*."""

    def python(code: str, timeout_s: float = SCRIPT_RUN.timeout_s) -> dict[str, Any]:
        """Run a Python script of yours against this job and get back its exit
        code, the end of its output and every picture it saved.

        The script runs in the job folder with the Python LangSlice runs in:
        it imports LangSlice (`langslice.open_job` with the job folder opens
        this job) and every package LangSlice is installed with. What it
        writes through the job is the job's, as a tool's write is; a picture
        it saves with `job.pictures.show` comes back here. Print what you want
        to read. The script is stopped after `timeout_s` seconds.

        Args:
            code: The whole script.
            timeout_s: Seconds the script may run.
        """
        return run_script(layout, code, timeout_s=timeout_s)

    python.__name__ = SCRIPT_TOOL
    return python


def run_script(
    layout: JobLayout, code: str, *, timeout_s: float = SCRIPT_RUN.timeout_s
) -> dict[str, Any]:
    """Save *code* as the job's next agent script, run it (see the module
    text) and return the tool's reply."""
    script = _next_script(layout)
    script.write_text(code, encoding="utf-8", newline="\n")
    log_folder = layout.logs_dir / "scripts"
    log_folder.mkdir(parents=True, exist_ok=True)
    log = log_folder / f"{script.stem}.log"
    views = ViewStore(layout)
    before = max((record.seq for record in views.records()), default=0)
    timed_out = False
    started = time.perf_counter()
    with log.open("w", encoding="utf-8", errors="replace") as output:
        process = subprocess.Popen(
            [sys.executable, str(script)],
            cwd=str(layout.folder),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        )
        try:
            code_exit = process.wait(timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            process.kill()
            code_exit = process.wait()
            timed_out = True
    log_call(
        layout,
        SCRIPT_TOOL,
        [str(script)],
        door="agent",
        outcome={
            "exit": code_exit,
            "seconds": round(time.perf_counter() - started, 3),
            **({"stopped": True} if timed_out else {}),
        },
    )
    printed = log.read_text(encoding="utf-8", errors="replace")
    shown = [record for record in views.records() if record.seq > before]
    reply: dict[str, Any] = {
        "script": layout.relative(script),
        "exit": code_exit,
        "output": printed[-SCRIPT_RUN.output_chars :],
    }
    if len(printed) > SCRIPT_RUN.output_chars:
        reply["output_cut"] = f"the last {SCRIPT_RUN.output_chars} characters; all in {log.name}"
    if timed_out:
        reply["stopped"] = f"the script ran past {timeout_s:g} s and was stopped"
    if shown:
        reply["pictures"] = [record.seq for record in shown]
        reply[TOOL_MEDIA_PARTS_KEY] = _pictures(layout, shown)
    return reply


def _next_script(layout: JobLayout) -> Path:
    layout.scripts_dir.mkdir(parents=True, exist_ok=True)
    taken = [
        int(path.stem.removeprefix(SCRIPT_RUN.prefix))
        for path in layout.scripts_dir.glob(f"{SCRIPT_RUN.prefix}*.py")
        if path.stem.removeprefix(SCRIPT_RUN.prefix).isdigit()
    ]
    return layout.scripts_dir / f"{SCRIPT_RUN.prefix}{max(taken, default=0) + 1:03d}.py"


def _pictures(layout: JobLayout, records: list[Any]) -> list[Any]:
    """Each saved picture as its number and caption, then the picture."""
    items: list[Any] = []
    for record in records:
        path = layout.folder / record.path / PICTURE_FILE
        try:
            with Image.open(path) as opened:
                picture = opened.convert("RGB")
        except OSError:
            continue
        items.append(f"picture {record.seq}" + (f": {record.caption}" if record.caption else ""))
        items.append(picture)
    return items
