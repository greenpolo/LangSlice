"""The ``machine`` tool: what the computer is doing now and over the last minutes."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from langslice.runtime.monitor import machine_now

if TYPE_CHECKING:
    from langslice.job.job import Job

HISTORY_MINUTES = 15.0
IDLE_HOLDER_GB = 1.0
IDLE_HOLDER_CPU_PCT = 5.0
SHORT_COMMAND_CHARS = 48


def machine_state(job: Job) -> dict[str, Any]:
    """The machine now and per minute of the last :data:`HISTORY_MINUTES`,
    with ``this_job`` the processes working in *job*'s folder."""
    found = machine_now(HISTORY_MINUTES)
    here = _same(str(job.layout.folder))
    now = found.get("now")
    if isinstance(now, dict):
        found["this_job"] = [
            process["pid"]
            for process in now.get("processes", [])
            if process.get("job") and _same(str(process["job"])) == here
        ]
        found["gpu_held_idle"] = [compact_process(row) for row in idle_gpu_holders(now)]
        found["now"] = {
            **now,
            "processes": [compact_process(process) for process in now.get("processes", [])],
        }
    return found


def short_command(command: str) -> str:
    """*command* as the program's name and its first words, paths cut to their last part."""
    words = command.replace("\\", "/").split()
    return " ".join(word.rsplit("/", 1)[-1] for word in words[:4])[:SHORT_COMMAND_CHARS]


def compact_process(process: dict[str, Any]) -> dict[str, Any]:
    """One process as ``pid``, what it is (``job``: the name of its job folder, else its short
    ``command``), its GPU and processor use and its memory; the empty ones left out."""
    job = process.get("job")
    what = {"job": str(job).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]} if job else {}
    if not what:
        what = {"command": short_command(str(process.get("command") or process.get("name", "")))}
    compact = {
        "pid": process.get("pid"),
        **what,
        "gpu_gb": process.get("gpu_gb"),
        "cpu_pct": process.get("cpu_pct"),
        "memory_gb": process.get("memory_gb"),
    }
    return {key: value for key, value in compact.items() if value is not None}


def idle_gpu_holders(now: dict[str, Any]) -> list[dict[str, Any]]:
    """The processes of a sample that hold GPU memory while using almost no processor: each one's
    ``pid``, ``gpu_gb``, ``job`` and ``command``, largest first. Memory they hold is cache a
    process keeps; it frees when that process ends or empties torch's cache."""
    held = [
        {key: process.get(key) for key in ("pid", "gpu_gb", "job", "command")}
        for process in now.get("processes", [])
        if (process.get("gpu_gb") or 0.0) >= IDLE_HOLDER_GB
        and (process.get("cpu_pct") or 0.0) < IDLE_HOLDER_CPU_PCT
    ]
    return sorted(held, key=lambda row: -(row["gpu_gb"] or 0.0))


def _same(path: str) -> str:
    """*path* as one spelling of the folder it names."""
    return os.path.normcase(os.path.realpath(path))
