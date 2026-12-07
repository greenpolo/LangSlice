"""Background work: a long operation that runs while the agent carries on.

A tool that takes minutes starts its work here and returns at once with the
work's id. The work runs on a thread of the job's :class:`BackgroundWork`
registry (:attr:`langslice.job.job.Job.background`): it runs its *land*
callable, which writes its result as its own
undo step and says what happened. The registry saves the pictures *land*
drew among the job's pictures (their numbers are the work's ``pictures``)
and keeps a notice per finished work until it is asked for:

- :meth:`BackgroundWork.notices` pops the work finished since the last call
  (a door puts their notices at the head of its next reply);
- :meth:`BackgroundWork.running` lists the work still running (status);
- :meth:`BackgroundWork.busy` names the running work on sections: a write to
  such a section is refused, ``BUSY`` (:meth:`langslice.job.job.Job.busy_refusal`);
- :meth:`BackgroundWork.wait_all` waits for every piece (submit).

**Other processes.** The registry lives in one process, but a job is open in
several at once (the MCP server, an agent's scripts, a kernel). Each piece of
work is also recorded as a file under ``logs/work/`` (``<pid>-<id>.json``),
written when it starts and when it finishes, so :meth:`BackgroundWork.elsewhere`
reads the work another live process is running: :meth:`BackgroundWork.busy`
refuses a write to its sections in every process, and status lists it. A
record of a process that has died counts as nothing running.

The callable is the caller's (an operation's fit), so this module imports
no operation and no provider.

**Giving way.** ``submit`` runs under the job's write lock and waits for the
work, whose landing needs that lock. While a thread that holds the lock
waits here, a work thread that would have to wait for the lock gives up
instead (:class:`langslice.job.folder.lock.LockYielded`, before it wrote
anything), and the waiting thread runs that work's landing itself.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.core.hardware import process_alive
from langslice.core.pictures.drawn import collecting, note_for
from langslice.job.folder.lock import FolderLock, LockYielded
from langslice.job.pictures import ViewStore, view_number
from langslice.job.steps.undo import UndoStore

if TYPE_CHECKING:
    from PIL import Image

    from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)

RUNNING, DONE, FAILED = "running", "done", "failed"
MAX_WORKERS = 32
ID_PREFIX = "w"

_WORKER = threading.local()


@dataclass
class Landed:
    """What a work's *land* callable did: ``done`` (its result written, or
    nothing to write) or ``failed`` (nothing written), the notice's text and
    the pictures it drew (saved by the registry)."""

    status: str
    text: str
    pictures: list[Image.Image] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)


@dataclass
class Work:
    """One piece of background work and, once finished, its notice."""

    id: str
    kind: str
    sections: tuple[str, ...]
    status: str = RUNNING
    started: float = 0.0
    finished: float | None = None
    notice: str = ""
    pictures: list[int] = field(default_factory=list)
    images: list[Image.Image] = field(default_factory=list)
    captions: list[str] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)
    registrations: dict[str, int] = field(default_factory=dict)
    delivered: bool = False

    pid: int = field(default_factory=os.getpid)

    def summary(self) -> dict[str, Any]:
        """The work as plain data (status, a script's view); work of another
        process names that process."""
        return {
            "id": self.id,
            **({"process": self.pid} if self.pid != os.getpid() else {}),
            "kind": self.kind,
            "sections": list(self.sections),
            "status": self.status,
            "started": round(self.started, 3),
            **({"finished": round(self.finished, 3)} if self.finished is not None else {}),
            **({"notice": self.notice} if self.notice else {}),
            **({"pictures": list(self.pictures)} if self.pictures else {}),
        }


def notice_text(work: Work, text: str) -> str:
    """``"<id> <kind> of <sections> finished|failed: <text> Now registration
    <n> of <section>. Pictures #n, #m."``"""
    sections = ", ".join(work.sections) or "the stack"
    verb = "finished" if work.status == DONE else "failed"
    held = (
        " Now registration "
        + ", ".join(f"{number} of {section}" for section, number in work.registrations.items())
        + "."
        if work.registrations
        else ""
    )
    pictures = (
        " Pictures " + ", ".join(f"#{seq}" for seq in work.pictures) + "." if work.pictures else ""
    )
    return f"{work.id} {work.kind} of {sections} {verb}: {text.strip()}{held}{pictures}"


def in_worker() -> bool:
    """Whether the calling thread is running a piece of background work."""
    return bool(getattr(_WORKER, "active", False))


@dataclass
class _Entry:
    work: Work
    land: Callable[[], Landed]
    future: Future[None] | None = None
    claimed: bool = False
    yielded: bool = False
    finished: threading.Event = field(default_factory=threading.Event)


class BackgroundWork:
    """The background work of one job (see the module text)."""

    def __init__(
        self,
        lock: FolderLock,
        undo: UndoStore,
        views: ViewStore,
        *,
        acting: Callable[[str], AbstractContextManager[None]],
        workspace: Callable[[], Workspace | None],
        records: Path | None = None,
    ) -> None:
        self._records = records
        self._folder_lock = lock
        self._undo = undo
        self._views = views
        self._acting = acting
        self._workspace = workspace
        self._lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        self._count = 0
        self._executor: ThreadPoolExecutor | None = None
        self._draining = threading.Event()

    def start(
        self,
        kind: str,
        sections: Sequence[str],
        land: Callable[[], Landed],
    ) -> Work:
        """Start one piece of work and return it at once (status ``running``).

        On a work thread: run *land*, which writes
        its result (its own undo step) and says what happened. An exception
        from *land* finishes the work as ``failed`` with the exception's text.
        """
        with self._lock:
            self._count += 1
            work = Work(
                id=f"{ID_PREFIX}{self._count}",
                kind=kind,
                sections=tuple(str(name) for name in sections),
                started=time.time(),
            )
            entry = _Entry(work=work, land=land)
            self._entries[work.id] = entry
            self._record(work)
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=MAX_WORKERS, thread_name_prefix="background-work"
                )
            entry.future = self._executor.submit(
                contextvars.copy_context().run, self._thread, entry
            )
        return work

    def get(self, work_id: str) -> Work | None:
        """The work named *work_id*, or None."""
        entry = self._entries.get(str(work_id))
        return entry.work if entry is not None else None

    def all(self) -> list[Work]:
        """Every piece of work this job started, oldest first."""
        with self._lock:
            return [entry.work for entry in self._entries.values()]

    def running(self) -> list[Work]:
        """The work still running in this process, oldest first."""
        return [work for work in self.all() if work.status == RUNNING]

    def elsewhere(self) -> list[Work]:
        """The work other live processes are running on this job, oldest first
        (their records under ``logs/work/``)."""
        if self._records is None or not self._records.is_dir():
            return []
        found: list[Work] = []
        for path in self._records.glob("*.json"):
            try:
                held = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            pid = int(held.get("pid", 0))
            if pid == os.getpid() or held.get("status") != RUNNING or not process_alive(pid):
                continue
            found.append(
                Work(
                    id=str(held.get("id", "")),
                    kind=str(held.get("kind", "")),
                    sections=tuple(str(name) for name in held.get("sections", [])),
                    started=float(held.get("started", 0.0)),
                    pid=pid,
                )
            )
        return sorted(found, key=lambda work: work.started)

    def busy(self, sections: Iterable[str]) -> dict[str, Work]:
        """The running work on each of *sections* that has one, by section, in
        this process or another, leaving out the work whose landing is running
        on the calling thread (its own writes are what it was started for)."""
        landing = getattr(_WORKER, "landing", None)
        everywhere = [*self.running(), *self.elsewhere()]
        found: dict[str, Work] = {}
        for section in sections:
            for work in everywhere:
                if section in work.sections and (work.id != landing or work.pid != os.getpid()):
                    found[str(section)] = work
                    break
        return found

    def started(self) -> int:
        """Return how many pieces of work this job started.

        Returns
        -------
        int
            The count, the number of the last work started.
        """
        with self._lock:
            return self._count

    def notices(self, *, among: int | None = None) -> list[Work]:
        """Return the work finished since the last call, each handed out once.

        Parameters
        ----------
        among
            Only the first *among* pieces started: a reply leaves out the
            work its own call started (:meth:`started` before the call).
            None: every piece.

        Returns
        -------
        list of Work
            The finished work not handed out yet, oldest first.
        """
        with self._lock:
            entries = list(self._entries.values())[:among]
            ready = [
                entry.work
                for entry in entries
                if entry.work.status != RUNNING and not entry.work.delivered
            ]
            for work in ready:
                work.delivered = True
        return ready

    def wait_all(self, timeout: float | None = None) -> list[Work]:
        """Wait until every piece of work started so far has finished; return them.

        Called by a thread that holds the job's write lock (``submit``),
        work that would wait for the lock gives way and its landing runs on
        the calling thread (module text). *timeout* None waits as long as it
        takes; otherwise the work still running at the deadline stays running.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        holding = self._folder_lock.held_here()
        if holding:
            self._draining.set()
        try:
            while True:
                with self._lock:
                    pending = [
                        entry for entry in self._entries.values() if not entry.finished.is_set()
                    ]
                if not pending:
                    break
                for entry in pending:
                    left = None if deadline is None else max(0.0, deadline - time.monotonic())
                    if entry.future is not None:
                        try:
                            entry.future.result(timeout=left)
                        except TimeoutError:
                            return self.all()
                    if entry.yielded and not entry.finished.is_set():
                        self._land(entry, retry=True)
                    if not entry.finished.wait(timeout=left):
                        return self.all()
        finally:
            if holding:
                self._draining.clear()
        return self.all()

    def wait_any(self, timeout: float | None = None, poll: float = 0.25) -> bool:
        """Wait until a piece of work running now has finished (at once when
        none runs); False when *timeout* passed first. For a caller that does
        not hold the job's write lock (the agent session between turns)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                pending = [entry for entry in self._entries.values() if not entry.finished.is_set()]
            if not pending:
                return True
            if any(entry.finished.wait(poll / len(pending)) for entry in pending):
                return True
            if deadline is not None and time.monotonic() >= deadline:
                return False

    def gives_way(self) -> bool:
        """Whether a work thread waiting for the job's lock should give up now."""
        return self._draining.is_set()

    def _thread(self, entry: _Entry) -> None:
        _WORKER.active = True
        try:
            self._land(entry, retry=False)
        except LockYielded:
            entry.yielded = True
        except Exception as exc:
            logger.warning("Background work %s failed", entry.work.id, exc_info=True)
            self._finish(entry, Landed(status=FAILED, text=f"{type(exc).__name__}: {exc}"))
        finally:
            _WORKER.active = False

    def _land(self, entry: _Entry, *, retry: bool) -> None:
        """Run the entry's landing once (on whichever thread claims it) and finish it."""
        with self._lock:
            if entry.claimed and not retry:
                return
            entry.claimed = True
        outer = getattr(_WORKER, "landing", None)
        _WORKER.landing = entry.work.id
        mark = len(self._undo.registered)
        try:
            with self._pictures(entry) as drawn, self._acting(entry.work.kind):
                landed = entry.land()
                drawn.extend(landed.pictures)
            entry.work.registrations = self._undo.registered_since(mark)
        except LockYielded:
            with self._lock:
                entry.claimed = False
            raise
        except Exception as exc:
            logger.warning("Background work %s failed", entry.work.id, exc_info=True)
            landed = Landed(status=FAILED, text=f"{type(exc).__name__}: {exc}")
        finally:
            _WORKER.landing = outer
        self._finish(entry, landed)

    @contextmanager
    def _pictures(self, entry: _Entry) -> Iterator[list[Image.Image]]:
        """Collect what the core notes while the landing draws, then save the
        pictures it hands back among the job's pictures (their numbers on the
        work). Saving never fails the work."""
        drawn: list[Image.Image] = []
        with collecting() as notes:
            yield drawn
        if not drawn:
            return
        workspace = self._workspace()
        held = [note_for(image, notes) for image in drawn]
        entry.work.captions = [str(note.caption or "") if note is not None else "" for note in held]
        try:
            names = self._views.save_new(
                tool=entry.work.kind,
                pictures=list(zip(drawn, held, strict=True)),
                arguments={"work": entry.work.id, "sections": list(entry.work.sections)},
                atlas=workspace.atlas if workspace is not None else None,
            )
            entry.work.pictures = [view_number(name) for name in names]
        except Exception:
            logger.warning("Could not save the pictures of %s", entry.work.id, exc_info=True)
        entry.work.images = list(drawn)

    def _finish(self, entry: _Entry, landed: Landed) -> None:
        work = entry.work
        with self._lock:
            work.status = DONE if landed.status == DONE else FAILED
            work.result = dict(landed.result)
            work.finished = time.time()
            work.notice = notice_text(work, landed.text)
        self._record(work)
        entry.finished.set()

    def _record(self, work: Work) -> None:
        """Write *work*'s record for other processes; a failure is only logged."""
        if self._records is None:
            return
        path = self._records / f"{work.pid}-{work.id}.json"
        held = {
            "id": work.id,
            "pid": work.pid,
            "kind": work.kind,
            "sections": list(work.sections),
            "status": work.status,
            "started": work.started,
            "finished": work.finished,
        }
        try:
            self._records.mkdir(parents=True, exist_ok=True)
            spare = path.with_suffix(".tmp")
            spare.write_text(json.dumps(held), encoding="utf-8")
            os.replace(spare, path)
        except OSError:
            logger.warning("Could not record background work %s", work.id, exc_info=True)

    def close(self) -> None:
        """Wait for every piece of work, then stop the work threads."""
        self.wait_all()
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True)
