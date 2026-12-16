"""The job: one stack's state and everything that keeps it consistent."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.core.jsonable import JsonObject
from langslice.core.sections import images as section_images
from langslice.core.sections.discovery import section_files
from langslice.core.space import as_plane
from langslice.core.stack import record_store
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack, initial_positions
from langslice.job.checkpoint import Checkpoints, Stamp, file_stamp, state_from_file
from langslice.job.folder import recent
from langslice.job.folder.layout import (
    JobLayout,
    check_owner,
    locate_job_folder,
    write_job_file,
)
from langslice.job.folder.lock import FolderLock
from langslice.job.host_inputs import (
    apply_host_inputs,
    changed_inputs,
    check_damaged_regions,
    host_damaged_ids,
    inputs_changed,
)
from langslice.job.settings.spec import JobSpec
from langslice.job.state_file import (
    Checkpoint,
    read_checkpoint,
    stack_from_json,
    stack_to_json,
)
from langslice.job.steps.history import SCRIPT, SectionHistories
from langslice.job.steps.journal import Journal
from langslice.job.views import DiscardedViews, ViewStore

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)


def ingest(spec: JobSpec, workspace: Workspace) -> Stack:
    """Discover the folder and build the stack state, no model: every section starts at
    ``position.start_mm`` plus its index times ``position.interval_um``, clamped to the
    atlas, as ABBA places a new stack.
    """
    names = list(section_files(workspace.image_folder, workspace.images))
    if not names:
        raise ValueError(f"No slice images found in {workspace.image_folder}")

    pos_lo, pos_hi = workspace.position_range
    places = initial_positions(len(names), (pos_lo, pos_hi), spec.start_mm, spec.interval_mm)
    state = Stack(
        image_folder=workspace.image_folder,
        atlas=spec.atlas,
        plane=as_plane(spec.plane),
        interval_mm=spec.interval_mm,
        thickness_mm=spec.thickness_mm,
        spec=spec.to_dict(),
        slices=[
            Section(
                id=name,
                index_original=index,
                index_corrected=index,
                position_mm=round(places[index], 4),
            )
            for index, name in enumerate(names)
        ],
    )
    state.notes.append(
        f"ingest: {len(names)} sections, atlas {spec.atlas} ({spec.plane}) "
        f"spans {pos_lo:.2f}-{pos_hi:.2f} mm; initial positions "
        f"{places[0]:.2f} to {places[-1]:.2f} mm"
    )
    workspace.progress(f"[ingest] {len(names)} sections from {workspace.image_folder}")
    return state


def _log_migrated(layout: JobLayout, read: Checkpoint | None) -> None:
    if read is not None and read.upgraded:
        layout.log_event("migrated", migrations=list(read.migrations))


def _say_dropped(workspace: Workspace, read: Checkpoint | None) -> None:
    if read is not None and read.notice:
        workspace.progress(f"[job] {read.notice}")


class Job:
    """One stack being registered: its state, its rules and its files.

    Build one with :meth:`open` (resume or ingest, then the first checkpoint), or
    around a state already in hand (``Job(state, spec, layout=...)``: nothing read or
    written until the first operation; the state file as it stands on disk then counts
    as already seen, unless *seen* gives its stamp taken before it was read).
    *persist* False: the job writes nothing at all. *lock* is the folder's write lock
    (None makes one), *views* the store of the pictures the model was shown (None makes
    one), *workspace* what the job's sections and atlas are read through.
    """

    def __init__(
        self,
        state: Stack,
        spec: JobSpec,
        *,
        layout: JobLayout,
        seen: Stamp = None,
        lock: FolderLock | None = None,
        persist: bool = True,
        views: ViewStore | None = None,
        workspace: Workspace | None = None,
    ) -> None:
        self.state = state
        self.spec = spec
        self.layout = layout
        self.persist = persist
        self.lock = lock if lock is not None else FolderLock(layout.folder)
        self.host_damaged = frozenset(host_damaged_ids(spec))
        self.picture_cap: int | None = None
        self.histories = SectionHistories(layout)
        self.checkpoints = Checkpoints(state, layout, self.lock, persist=persist, seen=seen)
        self.journal = Journal(state, self.histories, self.lock, persist=persist)
        self.resumed = False
        self.views: ViewStore = views if views is not None else ViewStore(layout)
        self.views.step_source = lambda: self.journal.last_step
        self.views.registration_source = self._registration_numbers
        self._deformations: record_store.RecordStore | None = None
        self._acting = threading.local()
        self._peeked: dict[str, Any] | None = None
        self._peek_stamp: Stamp = None
        if workspace is not None:
            self.workspace = workspace

    @classmethod
    def open(
        cls,
        spec: JobSpec,
        workspace: Workspace,
        *,
        folder: str | os.PathLike[str] | None = None,
    ) -> Job:
        """Open the job folder (*folder*; default
        :func:`~langslice.job.folder.layout.locate_job_folder`: ``spec.job_dir``, else
        ``<images>/langslice``, else, when that cannot be written,
        ``~/.langslice/jobs/<id>/``).

        A folder holding the job of another image folder is refused (``ValueError``), as is
        a job folder or checkpoint of another format. ``job.json`` gets this spec, then the
        checkpoint is resumed (``spec.resume``) or the folder ingested, and the first
        checkpoint written; the open is a line of ``logs/events.jsonl`` and of the recent
        jobs list. A fresh job writes each section's opening history line. A resume whose
        spec supplies other ``inputs`` than the checkpoint was made from is refused
        (:class:`InputsChanged`, naming the keys and how to start fresh) before anything is
        written.
        """
        if folder is None:
            folder = locate_job_folder(
                workspace.image_folder, spec.job_dir, emit=workspace.progress
            )
        images = Path(os.path.abspath(workspace.image_folder))
        layout = JobLayout(Path(os.path.abspath(folder)), images)
        check_owner(layout)
        layout.ensure()
        lock = FolderLock(layout.folder)
        if workspace.job_folder is None:
            workspace.job_folder = str(layout.folder)
        with lock.held():
            state = None
            resumed = False
            read: Checkpoint | None = None
            if spec.resume:
                read = read_checkpoint(str(layout.state_file))
                state = None if read is None else state_from_file(read.fields, layout.state_file)
                changed = [] if state is None else changed_inputs(state.spec, spec)
                if changed:
                    raise inputs_changed(layout.folder, changed)
            write_job_file(layout, spec=spec.to_dict())
            if state is not None:
                resumed = True
                workspace.progress(f"[ingest] resuming from {layout.state_file}")
                _say_dropped(workspace, read)
                state.spec = spec.to_dict()
                state.image_folder = str(images)
                state.submitted = False
            else:
                state = ingest(spec, workspace)
                apply_host_inputs(state, spec)
                check_damaged_regions(state, spec, workspace)
            section_images.ensure_opening(workspace, layout, state)
            job = cls(
                state,
                spec,
                layout=layout,
                lock=lock,
                workspace=workspace,
            )
            job.resumed = resumed
            if not resumed:
                job.journal.record_opening()
            job.checkpoints.write()
        _log_migrated(layout, read)
        layout.log_event("open", resumed=resumed)
        recent.remember(layout.folder, images, spec.atlas)
        return job

    @classmethod
    def load(
        cls,
        spec: JobSpec,
        workspace: Workspace,
        *,
        folder: str | os.PathLike[str],
        persist: bool = True,
    ) -> Job:
        """Open an existing job folder as it stands, writing nothing.

        The state is the folder's checkpoint as saved (``FileNotFoundError`` without one;
        a newer one is refused, ``ValueError``); ``job.json`` and the state file are not
        rewritten, so a job loaded beside a running agent changes nothing until its first
        write. A folder holding another image folder's job is refused (``ValueError``).
        *persist* False: the job writes nothing at all (:attr:`persist`).
        """
        images = Path(os.path.abspath(workspace.image_folder))
        layout = JobLayout(Path(os.path.abspath(folder)), images)
        check_owner(layout)
        if workspace.job_folder is None:
            workspace.job_folder = str(layout.folder)
        seen = file_stamp(str(layout.state_file))
        read = read_checkpoint(str(layout.state_file))
        if read is None:
            raise FileNotFoundError(f"No job state in {layout.folder}")
        state = state_from_file(read.fields, layout.state_file)
        _say_dropped(workspace, read)
        job = cls(
            state,
            spec,
            layout=layout,
            seen=seen,
            persist=persist,
            views=None if persist else DiscardedViews(layout),
            workspace=workspace,
        )
        if section_images.ensure_opening(workspace, layout, job.state) or read.upgraded:
            if persist and os.access(layout.folder, os.W_OK):
                job._write_upgrade_if_writable()
        return job

    def _write_upgrade_if_writable(self) -> None:
        """:meth:`_write_upgrade`, kept in memory where the folder refuses it."""
        try:
            self._write_upgrade()
        except PermissionError as exc:
            logger.warning(
                "%s cannot be written (%s); the job is upgraded in memory",
                self.layout.folder,
                exc.strerror,
            )

    def _write_upgrade(self) -> None:
        """Write the state at the current format, re-read under the lock; nothing if no upgrade."""
        workspace = self.workspace
        assert workspace is not None
        with self.lock.held():
            read = read_checkpoint(self.checkpoints.path)
            if read is not None:
                self.state.replace_with(state_from_file(read.fields, self.checkpoints.path))
            made = section_images.ensure_opening(workspace, self.layout, self.state)
            if read is None or read.upgraded or made:
                self.checkpoints.write()
            else:
                self.checkpoints.stamp = file_stamp(self.checkpoints.path)
        _log_migrated(self.layout, read)

    @property
    def workspace(self) -> Workspace | None:
        """The workspace the job's sections and atlas are read through: every checkpoint
        rewrites ``registration.json`` through it, and its made section images are read
        from this job's folder.
        """
        return self.checkpoints.workspace

    @workspace.setter
    def workspace(self, workspace: Workspace | None) -> None:
        """The workspace the job's sections and atlas are read through: every checkpoint
        rewrites ``registration.json`` through it, and its made section images are read
        from this job's folder."""
        self.checkpoints.workspace = workspace
        if workspace is not None and workspace.job_folder is None:
            workspace.job_folder = str(self.layout.folder)

    @property
    def folder(self) -> Path:
        """The job folder."""
        return self.layout.folder

    @property
    def engine_log(self) -> str | None:
        """Where the registration engines' own output goes while they fit
        (``logs/engine.log``); None for a job that persists nothing.
        """
        return str(self.layout.logs_dir / "engine.log") if self.persist else None

    @property
    def deformations(self) -> record_store.RecordStore:
        """Fitted records, saved in each section's folder (``sections/<name>/deformable/<key>``)."""
        if self._deformations is None:
            self._deformations = record_store.RecordStore(
                root=self.layout.sections_dir, folder_of=self.layout.deformable_dir
            )
        return self._deformations

    def _registration_numbers(self, ids: Sequence[str]) -> dict[str, int]:
        """The registration number each of *ids* holds now, where it holds a numbered one."""
        out: dict[str, int] = {}
        for section_id in ids:
            record = self.state.by_id(section_id)
            number = (
                self.histories.registration_number(self.state, record)
                if record is not None
                else None
            )
            if number is not None:
                out[section_id] = number
        return out

    @contextlib.contextmanager
    def acting(self, tool: str) -> Iterator[None]:
        """This thread runs *tool*'s call: the history lines its writes append name it."""
        outer = getattr(self._acting, "tool", None)
        self._acting.tool = tool
        try:
            yield
        finally:
            self._acting.tool = outer

    @property
    def actor(self) -> str:
        """The tool this thread runs (:meth:`acting`); ``script`` for none."""
        return getattr(self._acting, "tool", None) or SCRIPT

    @contextlib.contextmanager
    def writing(self) -> Iterator[dict[str, Any] | None]:
        """Hold the job folder's write lock and bring the state up to date.

        Every write goes lock -> :meth:`sync` (reload what another writer saved) -> apply
        -> :meth:`commit` -> unlock, so a running agent, CLI calls and scripts on one
        folder never overwrite each other. Yields what :meth:`sync` returned. Reentrant in
        this thread. A long operation computes outside it, from the state it read, and
        enters it only to apply: after the sync it checks that each section's inputs are
        unchanged and refuses a section whose inputs moved (``STALE_INPUT``). The section
        records are new objects after a reload: resolve them by id inside the block. The
        writes inside one outermost block share one write number in the section histories.
        """
        with self.lock.held():
            synced = self.sync()
            self.journal.open_write()
            try:
                yield synced
            finally:
                self.journal.close_write()

    @contextlib.contextmanager
    def reading(self) -> Iterator[None]:
        """For a read: the state brought up to date without waiting for another writer, then
        read beside this process's other reads; only a thread that writes is kept out.
        When no other thread holds the job, it is synced first: when another process holds
        the job folder's lock (a long fit applying) the state is read as that process last
        saved it. When another thread of this process reads or writes, the state in memory
        is already its latest.
        """
        with self.lock.alone_if_free() as alone:
            if alone:
                with self.lock.held_if_free() as free:
                    if free:
                        self.sync()
                if not free:
                    self._peek()
        with self.lock.shared():
            yield

    def _peek(self) -> None:
        stamp = file_stamp(self.checkpoints.path)
        if stamp in (self.checkpoints.stamp, self._peek_stamp):
            return
        try:
            read = read_checkpoint(self.checkpoints.path)
        except (OSError, ValueError):
            return
        if read is None:
            return
        held = stack_to_json(self.state)
        loaded = stack_to_json(state_from_file(read.fields, self.checkpoints.path))
        self._peek_stamp = stamp
        if loaded == held:
            return
        if self._peeked is None:
            self._peeked = held
        self.state.replace_with(stack_from_json(loaded))
        self.checkpoints.notify()

    def sync(self) -> dict[str, Any] | None:
        """Reload the state file if it changed on disk since this job last read or wrote it.

        Returns the state as this job held it before a reload, or ``None`` when nothing was
        reloaded. A file that does not parse (a script mid-write) is left alone and read at
        the next call.
        """
        if self._peeked is not None:
            self.state.replace_with(stack_from_json(self._peeked))
            self._peeked, self._peek_stamp = None, None
        state_stamp = file_stamp(self.checkpoints.path)
        if state_stamp == self.checkpoints.stamp:
            return None
        self.journal.forget()
        try:
            read = read_checkpoint(self.checkpoints.path)
        except (OSError, ValueError):
            logger.warning(
                "State file %s changed but does not read; keeping the job's state",
                self.checkpoints.path,
                exc_info=True,
            )
            return None
        self.checkpoints.stamp = state_stamp
        if read is None:
            return None
        held = stack_to_json(self.state)
        loaded = stack_to_json(state_from_file(read.fields, self.checkpoints.path))
        if loaded == held:
            return None
        self.state.replace_with(stack_from_json(loaded))
        logger.info("Reloaded %s: it changed on disk", self.checkpoints.path)
        self.checkpoints.notify()
        return held

    def snapshot(self) -> dict[str, Any]:
        """The state as it stands: take it before a write, hand it to :meth:`commit`."""
        return stack_to_json(self.state)

    def set_section(self, section_id: str, **fields: Any) -> bool:
        """The one door library code writes a section through: under :meth:`writing`, set
        *fields* on the section *section_id* as the state now stands, then :meth:`commit`.
        Checks only that the numbers written are finite (``BAD_ARGUMENT``, nothing written);
        False when nothing changed."""
        from langslice.core.refusal import RefusalCode, RefusedError

        bad = [name for name, value in fields.items() if not _finite(value)]
        if bad:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"{section_id}: {', '.join(bad)} hold a non-finite number"
            )
        with self.writing():
            record = self.state.by_id(section_id)
            if record is None:
                raise RefusedError(RefusalCode.NOT_FOUND, f"No section {section_id}")
            before = self.snapshot()
            changed = False
            for name, value in fields.items():
                if getattr(record, name) != value:
                    setattr(record, name, value)
                    changed = True
            if changed:
                self.commit(before)
            return changed

    def commit(self, before: dict[str, Any]) -> None:
        """Record one write, then checkpoint.

        A history line for each section the write changed. Call it inside :meth:`writing`,
        with *before*, the state as :meth:`snapshot` gave it, taken there.
        """
        with self.lock.held():
            self.journal.record(before, self.actor)
            self.checkpoints.write()

    def amend(self, before: JsonObject) -> None:
        """Record a change that belongs to the last write, then checkpoint.

        The deformations a write made stale are cleared after it: their history lines are
        appended under the write's number. Call it inside :meth:`writing`, with *before*
        from :meth:`snapshot`.
        """
        with self.lock.held():
            self.journal.amend(before, self.actor)
            self.checkpoints.write()

    def clear_stale_deformations(self) -> list[str]:
        """Drop deformations whose linear placement changed; checkpoint; their ids.

        A write that moves the position, orientation, cutting angles or transform makes the
        deformation fitted on the old placement stale. Called after every write.
        """
        with self.writing():
            before = self.snapshot()
            cleared = record_store.clear_stale(self.state)
            if cleared:
                self.amend(before)
        return cleared

    def close(self) -> None:
        """Finish the background writes (the pictures); the job stays usable."""
        self.views.flush()


def _finite(value: Any) -> bool:
    """Whether every number in *value* (a number, a sequence, a model or a mapping of them) is
    finite; anything that is not a number passes."""
    import math
    import numbers

    import numpy as np

    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, numbers.Real):
        return math.isfinite(float(value))
    if isinstance(value, np.ndarray):
        return _finite(value.tolist())
    if hasattr(value, "model_dump"):
        return _finite(value.model_dump())
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    return True
