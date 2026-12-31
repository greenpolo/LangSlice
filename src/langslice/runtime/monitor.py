"""What the machine is doing now, one sample taken in the caller: :func:`machine_now`."""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langslice.runtime.machine import GIB


@dataclass(frozen=True)
class Sampling:
    """How a sample of the machine is taken.

    *processes* listed per sample; *command_chars* of each one's command line; *job_depth* folders
    above a process's working folder searched for a job's ``job.json``; *share_s* over which the
    processor shares are measured; *query_s* an ``nvidia-smi`` call may take."""

    processes: int = 8
    command_chars: int = 160
    job_depth: int = 3
    share_s: float = 1.0
    query_s: float = 10.0


SAMPLING = Sampling()


def _gib(value: float) -> float:
    return round(float(value) / GIB, 2)


def _nvidia(query: str, fields: str) -> list[list[str]]:
    """Rows of ``nvidia-smi --query-<query>=<fields>``; none without the driver."""
    command = shutil.which("nvidia-smi")
    if command is None:
        return []
    try:
        done = subprocess.run(
            [command, f"--query-{query}={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=SAMPLING.query_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [[part.strip() for part in line.split(",")] for line in done.stdout.splitlines() if line]


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _gpu_rows() -> list[dict[str, Any]]:
    """Each GPU's facts, one ``nvidia-smi`` call."""
    found = []
    for row in _nvidia("gpu", "index,name,utilization.gpu,memory.used,memory.total,power.draw"):
        if len(row) < 6:
            continue
        used, total = _number(row[3]), _number(row[4])
        if used is not None and total is not None and used > 2 * total:
            used = None
        found.append(
            {
                "index": int(_number(row[0]) or 0),
                "name": row[1],
                "use_pct": _number(row[2]),
                "memory_used_gb": None if used is None else round(used / 1024, 2),
                "memory_total_gb": None if total is None else round(total / 1024, 2),
                "power_w": _number(row[5]),
            }
        )
    return found


def gpus() -> tuple[list[dict[str, Any]], dict[int, float | None]]:
    """Each GPU's facts and the GPU memory (GiB, None where unsaid) of each process holding one."""
    found = _gpu_rows()
    holders: dict[int, float | None] = {}
    for row in _nvidia("compute-apps", "pid,used_memory"):
        pid = _number(row[0]) if row else None
        if pid is None:
            continue
        mib = _number(row[1]) if len(row) > 1 else None
        holders[int(pid)] = None if mib is None else round(mib / 1024, 2)
    return found, holders


def _job_of(working: str | None) -> str | None:
    """The LangSlice job folder *working* is in, if any."""
    if not working:
        return None
    here = Path(working)
    for place in [here, *list(here.parents)[: SAMPLING.job_depth]]:
        if (place / "job.json").is_file():
            return str(place)
    return None


class Sampler:
    """A sample of the machine: keeps each process's processor time from its start to its sample."""

    def __init__(self) -> None:
        import psutil

        self._psutil = psutil
        self._times: dict[int, float] = {}
        self._at = time.monotonic()
        psutil.cpu_percent(interval=None)
        self._table()
        time.sleep(SAMPLING.share_s)

    def _table(self) -> list[tuple[int, str, int, float]]:
        """``(pid, name, memory bytes, processor share)`` of every process but the idle one."""
        listed = []
        for process in self._psutil.process_iter(["pid", "name", "memory_info", "cpu_times"]):
            info, spent = process.info.get("memory_info"), process.info.get("cpu_times")
            listed.append(
                (
                    int(process.info["pid"]),
                    process.info.get("name") or "",
                    info.rss if info else 0,
                    (spent.user + spent.system) if spent else 0.0,
                )
            )
        now = time.monotonic()
        wall = max(1e-6, now - self._at)
        rows = []
        times = {}
        for pid, name, memory, spent in listed:
            if pid == 0:
                continue
            times[pid] = spent
            before = self._times.get(pid, spent)
            rows.append((pid, name, memory, round(100.0 * max(0.0, spent - before) / wall, 1)))
        self._times, self._at = times, now
        return rows

    def sample(self) -> dict[str, Any]:
        """One sample of the machine: CPU, GPU, memory, disks and the busiest processes."""
        psutil = self._psutil
        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        gpu, holders = gpus()
        rows = self._table()
        count = SAMPLING.processes
        by_memory = sorted(rows, key=lambda row: -row[2])[:count]
        by_share = sorted(rows, key=lambda row: -row[3])[:count]
        on_gpu = sorted((row for row in rows if row[0] in holders), key=lambda row: -row[2])[:count]
        listed = {row[0]: row for row in [*by_memory, *by_share, *on_gpu]}
        return {
            "time": time.time(),
            "gpus": gpu,
            "cpu_pct": psutil.cpu_percent(interval=None),
            "cores": psutil.cpu_count(),
            "memory_used_gb": _gib(memory.total - memory.available),
            "memory_total_gb": _gib(memory.total),
            "page_file_used_gb": _gib(swap.used),
            "page_file_total_gb": _gib(swap.total),
            "disks": self._disks(),
            "processes": [
                self._process(row, holders)
                for row in sorted(listed.values(), key=lambda row: -row[2])
            ],
        }

    def _disks(self) -> list[dict[str, Any]]:
        psutil = self._psutil
        found = []
        for part in psutil.disk_partitions(all=False):
            try:
                usage = psutil.disk_usage(part.mountpoint)
            except (psutil.Error, OSError):
                continue
            found.append(
                {
                    "drive": part.mountpoint,
                    "free_gb": _gib(usage.free),
                    "total_gb": _gib(usage.total),
                }
            )
        return found

    def _process(self, row: tuple[int, str, int, float], holders: dict[int, float | None]) -> Any:
        psutil = self._psutil
        pid, name, memory, share = row
        try:
            held = psutil.Process(pid)
            command = " ".join(held.cmdline())[: SAMPLING.command_chars]
            working = held.cwd()
        except (psutil.Error, OSError):
            command, working = "", None
        return {
            "pid": pid,
            "name": name,
            "memory_gb": _gib(memory),
            "cpu_pct": share,
            "gpu_gb": holders.get(pid),
            "on_gpu": pid in holders,
            "job": _job_of(working),
            "command": command,
        }


def machine_now() -> dict[str, Any]:
    """The machine now: one sample taken here, its processor shares measured over
    :attr:`Sampling.share_s`."""
    return {"now": Sampler().sample()}
