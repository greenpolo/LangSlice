"""What the machine is doing, sampled in the background: :func:`machine_now`.

One monitor process per user (``python -m langslice.runtime.monitor``)
samples the machine every :data:`MONITOR` ``period_s``: each GPU's use, memory
and power and the processes holding it (``nvidia-smi``), the processors, the
memory and page file, each fixed drive's free space, and the processes using
the most memory, processor or GPU, each with the LangSlice job it works in
(the job folder its working folder is in). It keeps the last ``history_s`` in
``samples.json`` beside its lock (``~/.cache/langslice/monitor``), written
whole at every sample, and ends itself after ``idle_exit_s`` with no reader.
:func:`machine_now` starts it when none runs and answers the newest sample
with a minute-by-minute history, so an agent asks once instead of polling
(the ``machine`` tool). ``LANGSLICE_MONITOR=off`` samples once in the
caller instead.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from langslice.runtime.processes import module_command, start_detached

FOLDER_VARIABLE = "LANGSLICE_MONITOR_FOLDER"
SWITCH_VARIABLE = "LANGSLICE_MONITOR"
GIB = 2**30


@dataclass(frozen=True)
class Monitor:
    """How the monitor samples and how long it keeps going.

    *period_s* between samples; *history_s* of samples kept; *idle_exit_s*
    without a reader before it ends; *processes* listed per sample (the
    most memory, the most processor, and every GPU holder among them);
    *command_chars* of each one's command line; *job_depth* folders above a
    process's working folder searched for a job's ``job.json``; *start_wait_s*
    a reader waits for a monitor it started to write its first sample, whose
    processor shares are measured over *first_share_s*; *query_s* an
    ``nvidia-smi`` call may take."""

    period_s: float = 5.0
    history_s: float = 1800.0
    idle_exit_s: float = 1800.0
    processes: int = 8
    command_chars: int = 160
    job_depth: int = 3
    start_wait_s: float = 20.0
    first_share_s: float = 1.0
    query_s: float = 10.0


MONITOR = Monitor()


def folder() -> Path:
    """The monitor's folder: its lock, its samples and the readers' mark."""
    given = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(given) if given else Path.home() / ".cache" / "langslice" / "monitor"


def _samples_file() -> Path:
    return folder() / "samples.json"


def _read_mark() -> Path:
    return folder() / "read.mark"


def _lock() -> FileLock:
    return FileLock(str(folder() / "monitor.lock"))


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
            timeout=MONITOR.query_s,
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
    """Each GPU's facts and the GPU memory (GiB, None where the driver does
    not say, as Windows' WDDM does not) of each process holding one."""
    found = _gpu_rows()
    holders: dict[int, float | None] = {}
    for row in _nvidia("compute-apps", "pid,used_memory"):
        pid = _number(row[0]) if row else None
        if pid is None:
            continue
        mib = _number(row[1]) if len(row) > 1 else None
        holders[int(pid)] = None if mib is None else round(mib / 1024, 2)
    return found, holders


@dataclass(frozen=True)
class BusyGpu:
    """When a GPU turn warns: the first GPU's memory, every process's, is over
    *memory_share* taken, or its use over *use_share* (``nvidia-smi``),
    looked at most once per *check_s* (a turn is often a short fit); a
    process warns at most once per *every_s*. The warning says which work
    runs well on the processor (*cpu_steps*): Elastix does; the torch fits
    do not (a stack fit of 903 pairs at 100 um took 143 s on 24 cores,
    against seconds on the GPU)."""

    memory_share: float = 0.85
    use_share: float = 0.9
    check_s: float = 30.0
    every_s: float = 300.0
    cpu_steps: str = (
        "Elastix runs there already (an affine or B-spline per section in place "
        "of a GPU warp); the torch fits (the stack searches, FireANTs, STalign, "
        "emlddmm, SPOmiAlign) run many times slower on the processor, so those "
        "are worth the wait"
    )


BUSY_GPU = BusyGpu()
_LAST_NOTE = [-float("inf")]
_LAST_CHECK = [-float("inf")]


def gpu_use() -> tuple[float, float, float | None] | None:
    """``(taken GiB, total GiB, use share or None)`` of the first GPU, across
    every process on it; None without ``nvidia-smi`` or a GPU it reads."""
    rows = _gpu_rows()
    if not rows:
        return None
    first = rows[0]
    taken, total = first["memory_used_gb"], first["memory_total_gb"]
    if taken is None or total is None:
        return None
    use = first["use_pct"]
    return float(taken), float(total), None if use is None else float(use) / 100.0


def busy_note() -> str:
    """What a GPU turn warns when the GPU is busy (:class:`BusyGpu`), empty
    when it is not, or when this process looked or warned lately."""
    now = time.monotonic()
    if now - _LAST_NOTE[0] < BUSY_GPU.every_s or now - _LAST_CHECK[0] < BUSY_GPU.check_s:
        return ""
    _LAST_CHECK[0] = now
    found = gpu_use()
    if found is None:
        return ""
    taken, total, use = found
    full = total > 0 and taken / total > BUSY_GPU.memory_share
    working = use is not None and use > BUSY_GPU.use_share
    if not (full or working):
        return ""
    _LAST_NOTE[0] = now
    used = "" if use is None else f", {use:.0%} in use"
    return (
        f"the GPU is busy: {taken:.1f} of {total:.1f} GB taken by every process on it{used}. "
        f"GPU work shares it with the rest while it is this busy. On the processor, "
        f"{BUSY_GPU.cpu_steps}."
    )


def _job_of(working: str | None) -> str | None:
    """The LangSlice job folder *working* is in, if any."""
    if not working:
        return None
    here = Path(working)
    for place in [here, *list(here.parents)[: MONITOR.job_depth]]:
        if (place / "job.json").is_file():
            return str(place)
    return None


@dataclass(frozen=True)
class _WindowsTable:
    """``NtQuerySystemInformation``'s process class, the status it answers
    for a buffer too small, and the buffer's first size and growth."""

    process_information: int = 5
    too_small: int = 0xC0000004
    first_bytes: int = 1 << 20
    slack_bytes: int = 1 << 16


WINDOWS_TABLE = _WindowsTable()


def _windows_table() -> list[tuple[int, str, int, float]]:
    """``(pid, name, working set bytes, processor seconds)`` of every
    process, from one ``NtQuerySystemInformation`` snapshot: asking each
    process in turn takes most of a second per sixty processes on Windows,
    where every protected one falls back to a snapshot of its own."""
    import ctypes

    ntdll = ctypes.WinDLL("ntdll")
    size = ctypes.c_ulong(WINDOWS_TABLE.first_bytes)
    buffer = ctypes.create_string_buffer(size.value)
    status = 0
    for _ in range(8):
        buffer = ctypes.create_string_buffer(size.value)
        status = ntdll.NtQuerySystemInformation(
            WINDOWS_TABLE.process_information, buffer, size, ctypes.byref(size)
        )
        if status & 0xFFFFFFFF != WINDOWS_TABLE.too_small:
            break
        size = ctypes.c_ulong(size.value + WINDOWS_TABLE.slack_bytes)
    if status != 0:
        return []
    base = ctypes.addressof(buffer)
    end = base + len(buffer)
    found = []
    offset = 0
    while True:
        (step,) = struct.unpack_from("<I", buffer, offset)
        user, kernel = struct.unpack_from("<qq", buffer, offset + 40)
        (length,) = struct.unpack_from("<H", buffer, offset + 56)
        (pointer,) = struct.unpack_from("<Q", buffer, offset + 64)
        (pid,) = struct.unpack_from("<Q", buffer, offset + 80)
        (working,) = struct.unpack_from("<Q", buffer, offset + 144)
        inside = pointer and length and base <= pointer and pointer + length <= end
        name = ctypes.wstring_at(pointer, length // 2) if inside else ""
        found.append((int(pid), name, int(working), (user + kernel) / 1e7))
        if step == 0:
            return found
        offset += step


class Sampler:
    """The monitor's sampling: keeps each process's processor time between
    samples, so its share is measured over the period."""

    def __init__(self) -> None:
        import psutil

        self._psutil = psutil
        self._times: dict[int, float] = {}
        self._at = time.monotonic()
        psutil.cpu_percent(interval=None)
        self._table()
        time.sleep(MONITOR.first_share_s)

    def _table(self) -> list[tuple[int, str, int, float]]:
        """``(pid, name, memory bytes, processor share)`` of every process
        but the idle one, the share in percent of one core over the time
        since the last call."""
        if sys.platform == "win32":
            listed = _windows_table()
        else:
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
        """One sample of the machine (module text)."""
        psutil = self._psutil
        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        gpu, holders = gpus()
        rows = self._table()
        count = MONITOR.processes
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
            command = " ".join(held.cmdline())[: MONITOR.command_chars]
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


def _write(samples: list[dict[str, Any]]) -> None:
    path = _samples_file()
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    os.replace(part, path)


def run(clock: Callable[[], float] = time.monotonic) -> None:
    """The monitor's loop: sample, keep the history, write it, until no one
    has read it for ``idle_exit_s``. A second monitor ends at once."""
    folder().mkdir(parents=True, exist_ok=True)
    lock = _lock()
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return
    try:
        sampler = Sampler()
        kept: list[dict[str, Any]] = []
        _read_mark().touch()
        while True:
            started = clock()
            kept.append(sampler.sample())
            cutoff = kept[-1]["time"] - MONITOR.history_s
            kept = [sample for sample in kept if sample["time"] >= cutoff]
            light = [_summary(sample) for sample in kept[:-1]]
            _write([*light, kept[-1]])
            try:
                idle = time.time() - _read_mark().stat().st_mtime
            except OSError:
                idle = 0.0
            if idle > MONITOR.idle_exit_s:
                return
            time.sleep(max(0.0, MONITOR.period_s - (clock() - started)))
    finally:
        lock.release()


def _summary(sample: dict[str, Any]) -> dict[str, Any]:
    """A sample without its process and disk lists: what history keeps."""
    return {key: value for key, value in sample.items() if key not in ("processes", "disks")}


def _running() -> bool:
    lock = _lock()
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    lock.release()
    return False


def machine_now(minutes: float = 15.0) -> dict[str, Any]:
    """The newest sample of the machine and, per minute of the last
    *minutes*, the means of the GPU's use and memory, the processors' share
    and the memory used. Starts the monitor when none runs (the first answer
    then holds one sample). ``LANGSLICE_MONITOR=off`` starts none and
    answers one sample taken here."""
    if os.environ.get(SWITCH_VARIABLE, "on").strip().lower() in ("off", "0", "false"):
        return {"now": Sampler().sample(), "per_minute": [], "monitor": "off: one sample"}
    folder().mkdir(parents=True, exist_ok=True)
    _read_mark().touch()
    started = False
    if not _running():
        start_detached(module_command("langslice.runtime.monitor"), folder() / "monitor.log")
        started = True
    samples = _samples(MONITOR.start_wait_s if started else 0.0)
    if not samples:
        return {"monitor": "starting: no sample yet; ask again in a few seconds"}
    newest = samples[-1]
    since = newest["time"] - 60.0 * float(minutes)
    history = _per_minute([sample for sample in samples if sample["time"] >= since])
    return {
        "now": newest,
        "per_minute": history,
        "sampled_every_s": MONITOR.period_s,
        "kept_from": samples[0]["time"],
        "monitor": "started now" if started else "running",
    }


def _samples(wait_s: float) -> list[dict[str, Any]]:
    deadline = time.monotonic() + wait_s
    while True:
        try:
            held = json.loads(_samples_file().read_text(encoding="utf-8"))
            found = list(held.get("samples", []))
        except (OSError, ValueError):
            found = []
        fresh = found and time.time() - found[-1]["time"] < 3 * MONITOR.period_s
        if fresh or time.monotonic() >= deadline:
            return found if fresh else []
        time.sleep(0.25)


def _per_minute(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    minutes: dict[int, list[dict[str, Any]]] = {}
    for sample in samples:
        minutes.setdefault(int(sample["time"] // 60), []).append(sample)
    rows = []
    for minute, held in sorted(minutes.items()):

        def mean(values: list[float | None]) -> float | None:
            kept = [float(v) for v in values if v is not None]
            return round(sum(kept) / len(kept), 1) if kept else None

        first = [sample["gpus"][0] if sample["gpus"] else {} for sample in held]
        rows.append(
            {
                "minute": time.strftime("%H:%M", time.localtime(minute * 60)),
                "gpu_use_pct": mean([gpu.get("use_pct") for gpu in first]),
                "gpu_memory_used_gb": mean([gpu.get("memory_used_gb") for gpu in first]),
                "cpu_pct": mean([sample["cpu_pct"] for sample in held]),
                "memory_used_gb": mean([sample["memory_used_gb"] for sample in held]),
            }
        )
    return rows


if __name__ == "__main__":
    run()
    sys.exit(0)
