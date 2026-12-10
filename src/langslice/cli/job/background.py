"""Background runs of the agent CLI: ``--background``, ``runs [ID]``, ``wait [ID]``.

A long verb (``Verb.long`` in :mod:`langslice.toolbox.catalog`: the fits,
``export_maps``) answers at once with a run id when given
``--background``: the same command is started again as a detached process
(:func:`langslice.runtime.processes.start_detached`) that runs the verb and
saves its envelope. Each run is one record, ``logs/runs/<id>.json`` in the job
folder (:class:`langslice.runtime.files.Records`: ``id``, ``verb``,
``arguments``, ``state`` running/finished/lost, ``started_at``, ``pid``, and
once finished ``finished_at``, ``exit`` and the ``envelope``), with the
process's stderr in ``logs/runs/<id>.log``. A run whose process is gone without
an answer reads as ``lost``.

Where a process may outlive the command that started it
(:func:`detaching`), a long verb called without ``--background`` runs the
same way: the call starts the run and waits for it, at most :data:`WAIT_S`,
so a harness that ends the command (Codex ends commands its agent has left
running) ends only the waiting; the run goes on and ``wait`` collects it.
"""

from __future__ import annotations

import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langslice.cli.job.parsers import verb_flags
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import Records
from langslice.runtime.processes import (
    DETACHED,
    module_command,
    process_alive,
    start_detached,
)

START_GRACE_S = 120.0
POLL_S = 0.25
WAIT_S = 30.0
WINDOWS = sys.platform == "win32"
DETACH_ENV = "LANGSLICE_DETACH"


def detaching() -> bool:
    """Whether a long verb called without ``--background`` runs detached
    here (:data:`DETACH_ENV`)."""
    value = os.environ.get(DETACH_ENV, "").strip().lower()
    if value in ("0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return True
    return not os.environ.get("CLAUDECODE")


def runs_dir(layout: JobLayout) -> Path:
    return layout.logs_dir / "runs"


def _records(layout: JobLayout) -> Records:
    return Records(runs_dir(layout))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_run(layout: JobLayout, verb: str, arguments: dict[str, Any]) -> tuple[str, Path]:
    """Record a run of *verb* that is starting; its id and its log."""
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    log = runs_dir(layout) / f"{run_id}.log"
    _records(layout).write(
        run_id,
        {
            "id": run_id,
            "verb": verb,
            "arguments": arguments,
            "state": "running",
            "started_at": _now(),
            "started": time.time(),
            "pid": None,
            "log": layout.relative(log),
        },
    )
    return run_id, log


def start(layout: JobLayout, verb: str, arguments: dict[str, Any], *, verbose: bool) -> str:
    """Start *verb* on the job in a detached process; its run id."""
    run_id, log = _new_run(layout, verb, arguments)
    start_detached(
        module_command(
            "langslice",
            "job",
            str(layout.folder),
            verb,
            *verb_flags(verb, arguments),
            "--run-id",
            run_id,
            *(["--verbose"] if verbose else []),
        ),
        log,
    )
    return run_id


def start_script(layout: JobLayout, interpreter: Path, argv: list[str]) -> str:
    """Start the script *argv* with *interpreter* in a detached process
    (``python --background``); its run id. The script's output, stdout and
    stderr together, is the run's log; its exit code is the run's."""
    run_id, log = _new_run(layout, "python", {"script": list(argv)})
    start_detached(
        module_command(
            "langslice.cli.job.script_run",
            str(layout.folder),
            run_id,
            str(interpreter),
            *argv,
        ),
        log,
    )
    return run_id


def log_tail(layout: JobLayout, record: dict[str, Any], lines: int = 40) -> list[str]:
    """The last *lines* lines of a run's log."""
    held = record.get("log")
    if not held:
        return []
    path = layout.folder / str(held)
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64 * 1024))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def begin(layout: JobLayout, run_id: str) -> None:
    """In the background process: say it runs (its pid).

    On Windows it also watches for :func:`cancel`'s request.
    """
    record = _records(layout).read(run_id) or {
        "id": run_id,
        "started_at": _now(),
        "started": time.time(),
    }
    if record.get("state") in (None, "running"):
        _records(layout).write(run_id, {**record, "state": "running", "pid": os.getpid()})
    if WINDOWS:
        threading.Thread(
            target=_interrupt_on_request,
            args=(cancel_path(layout, run_id),),
            name="langslice-cancel",
            daemon=True,
        ).start()


def cancel_path(layout: JobLayout, run_id: str) -> Path:
    """Name the file :func:`cancel` writes to end a run on Windows.

    Parameters
    ----------
    layout
        The job folder's layout the run belongs to.
    run_id
        The background run's id.

    Returns
    -------
    Path
        ``logs/runs/<id>.cancel``.
    """
    return runs_dir(layout) / f"{run_id}.cancel"


def _interrupt_on_request(path: Path) -> None:
    """Raise ``KeyboardInterrupt`` in the main thread once *path* exists.

    The run then ends through its own cleanup, as Ctrl-C ends it.
    """
    while not path.exists():
        time.sleep(POLL_S)
    path.unlink(missing_ok=True)
    signal.raise_signal(signal.SIGINT)


def finish(layout: JobLayout, run_id: str, envelope: dict[str, Any], exit: int) -> None:
    """In the background process: the run's answer."""
    record = _records(layout).read(run_id) or {"id": run_id}
    _records(layout).write(
        run_id,
        {
            **record,
            "state": "finished",
            "finished_at": _now(),
            "exit": exit,
            "envelope": envelope,
        },
    )


def read(layout: JobLayout, run_id: str) -> dict[str, Any] | None:
    """The run's record, ``state`` "lost" when its process is gone unanswered."""
    record = _records(layout).read(run_id)
    if record is None or record.get("state") != "running":
        return record
    pid = record.get("pid")
    if pid is None:
        if time.time() - float(record.get("started") or 0) > START_GRACE_S:
            return {**record, "state": "lost"}
        return record
    if not process_alive(pid):
        again = _records(layout).read(run_id) or record
        return again if again.get("state") != "running" else {**again, "state": "lost"}
    return record


def brief(record: dict[str, Any]) -> dict[str, Any]:
    """A run in one line: id, verb, state, times, exit."""
    return {
        key: record[key]
        for key in ("id", "verb", "state", "started_at", "finished_at", "exit")
        if key in record
    }


def listing(layout: JobLayout) -> list[dict[str, Any]]:
    """Every run of the job, newest first (brief)."""
    found = [read(layout, name) for name in _records(layout).names()]
    runs = [brief(record) for record in found if record is not None]
    return sorted(runs, key=lambda run: str(run.get("id")), reverse=True)


def latest(layout: JobLayout) -> str | None:
    runs = listing(layout)
    return str(runs[0]["id"]) if runs else None


CANCEL_GRACE_S = 10.0


def cancel(layout: JobLayout, run_id: str) -> None:
    """End the run's process (Ctrl-C on a call that waits for its own run).

    Linux and macOS: ``SIGTERM``. Windows: a request the run's own watcher
    turns into Ctrl-C (``KeyboardInterrupt``, its cleanup runs), then, if it
    still runs after :data:`CANCEL_GRACE_S`, its whole process tree ended.
    A console signal cannot reach it there: it has a console of its own.
    """
    record = _records(layout).read(run_id) or {}
    pid = record.get("pid")
    if (
        record.get("state") != "running"
        or not isinstance(pid, int)
        or pid <= 0
        or pid == os.getpid()
    ):
        return
    if WINDOWS:
        _cancel_windows(layout, run_id, pid)
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def _cancel_windows(layout: JobLayout, run_id: str, pid: int) -> None:
    cancel_path(layout, run_id).touch()
    deadline = time.monotonic() + CANCEL_GRACE_S
    while process_alive(pid):
        if time.monotonic() >= deadline:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                creationflags=DETACHED.creationflags,
            )
            return
        time.sleep(POLL_S)


def wait(layout: JobLayout, run_id: str, timeout: float | None) -> dict[str, Any] | None:
    """The run's record once it is no longer running (or at *timeout* seconds)."""
    deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
    while True:
        record = read(layout, run_id)
        if record is None or record.get("state") != "running":
            return record
        if deadline is not None and time.monotonic() >= deadline:
            return record
        time.sleep(POLL_S)
