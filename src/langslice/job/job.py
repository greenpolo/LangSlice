"""The job: one stack's state and everything that keeps it consistent."""

from __future__ import annotations

import contextlib
import logging
import math
import numbers
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.refusal import RefusedError
from langslice.core.sections import images as section_images
from langslice.core.sections.discovery import section_files
from langslice.core.space import as_plane
from langslice.core.stack import record_store
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack, initial_positions
from langslice.job.folder import recent
from langslice.job.folder.layout import (
    JobLayout,
    check_owner,
    locate_job_folder,
    read_job_file,
    write_job_file,
)
from langslice.job.folder.records import delete_replaced, held_records
from langslice.job.host_inputs import (
    apply_host_inputs,
    changed_inputs,
    check_damaged_regions,
    host_damaged_ids,
    inputs_changed,
)
from langslice.job.settings.spec import JobSpec
from langslice.job.stack_files import StackFiles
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
        atlas=spec.atlas,
        plane=as_plane(spec.plane),
        slices=[
            SectionRecord(
                id=name,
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


class Job:
    """One stack being registered: its state, its rules and its files.

    Build one with :meth:`open` (resume or ingest, then the first save) or :meth:`load`;
    *files* are the folder's state files as they were read (None: none were, and the first
    save writes every file). *persist* False: the job writes nothing at all. *views* is the
    store of the pictures the model was shown (None makes one), *workspace* what the job's
    sections and atlas are read through.

    The job publishes one stack (:attr:`state`) and never changes it in place. A write block
    (:meth:`writing`, one thread at a time) works on its own copy and publishes it as it ends;
    a read block (:meth:`reading`) keeps the stack it began with for its thread, so reads run
    side by side with each other and with a write.
    """

    def __init__(
        self,
        state: Stack,
        spec: JobSpec,
        *,
        layout: JobLayout,
        files: StackFiles | None = None,
        persist: bool = True,
        views: ViewStore | None = None,
        workspace: Workspace | None = None,
    ) -> None:
        self._published = state
        self.spec = spec
        self.layout = layout
        self.persist = persist
        self.host_damaged = frozenset(host_damaged_ids(spec))
        self.picture_cap: int | None = None
        self.files = files if files is not None else StackFiles(layout)
        self.views: ViewStore = views if views is not None else ViewStore(layout)
        self.workspace = workspace
        self.deformations = record_store.RecordStore(layout.deformable_dir)
        self._lock = threading.RLock()
        self._here = threading.local()
        self._open_writes = 0
        self._save_due = False
        self._saved_records = held_records(state)

    @property
    def state(self) -> Stack:
        """The stack as this thread sees it: its write block's copy, else the one its read
        block began with, else the one published now."""
        draft: Stack | None = getattr(self._here, "draft", None)
        if draft is not None:
            return draft
        pinned: Stack | None = getattr(self._here, "pinned", None)
        return self._published if pinned is None else pinned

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
        a job folder or state of another format. ``job.json`` gets this spec, then the
        state is resumed (``spec.resume``) or the folder ingested, and the state saved; the
        open is a line of ``logs/events.jsonl`` and of the recent jobs list. Opening deletes
        nothing in the folder. A resume whose spec supplies other ``inputs`` than the job was
        made from is refused (:class:`InputsChanged`, naming the keys and how to start fresh)
        before anything is written.
        """
        if folder is None:
            folder = locate_job_folder(
                workspace.image_folder, spec.job_dir, emit=workspace.progress
            )
        images = Path(os.path.abspath(workspace.image_folder))
        layout = JobLayout(Path(os.path.abspath(folder)), images)
        check_owner(layout)
        layout.ensure()
        if workspace.job_folder is None:
            workspace.job_folder = str(layout.folder)
        files = StackFiles(layout)
        state = None
        if spec.resume:
            state = files.load()
            held = read_job_file(layout) or {}
            changed = [] if state is None else changed_inputs(held.get("spec"), spec)
            if changed:
                raise inputs_changed(layout.folder, changed)
        write_job_file(layout, spec=spec.to_dict())
        resumed = state is not None
        if state is not None:
            workspace.progress(f"[ingest] resuming from {layout.folder}")
            state.submitted = False
        else:
            state = ingest(spec, workspace)
            apply_host_inputs(state, spec)
            check_damaged_regions(state, spec, workspace)
        section_images.ensure_opening(workspace, layout, state)
        job = cls(state, spec, layout=layout, files=files, workspace=workspace)
        job.commit()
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

        The state is the folder's state files as saved (``FileNotFoundError`` without them;
        another format is refused, ``ValueError``); ``job.json`` and the state files are not
        rewritten, so a job loaded beside a running agent changes nothing until its first
        write. A folder holding another image folder's job is refused (``ValueError``).
        *persist* False: the job writes nothing at all (:attr:`persist`).
        """
        images = Path(os.path.abspath(workspace.image_folder))
        layout = JobLayout(Path(os.path.abspath(folder)), images)
        check_owner(layout)
        if workspace.job_folder is None:
            workspace.job_folder = str(layout.folder)
        files = StackFiles(layout)
        state = files.load()
        if state is None:
            raise FileNotFoundError(f"No job state in {layout.folder}")
        job = cls(
            state,
            spec,
            layout=layout,
            files=files,
            persist=persist,
            views=None if persist else DiscardedViews(layout),
            workspace=workspace,
        )
        if section_images.ensure_opening(workspace, layout, job.state):
            if persist and os.access(layout.folder, os.W_OK):
                job.write_opening_if_writable()
        return job

    def write_opening_if_writable(self) -> None:
        """Save the state with the opening images made; kept in memory where the folder
        refuses it."""
        workspace = self.workspace
        assert workspace is not None
        try:
            with self.writing():
                if section_images.ensure_opening(workspace, self.layout, self.state):
                    self.commit()
        except PermissionError as exc:
            logger.warning(
                "%s cannot be written (%s); the opening images are kept in memory",
                self.layout.folder,
                exc.strerror,
            )

    @property
    def folder(self) -> Path:
        """The job folder."""
        return self.layout.folder

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        """Be this process's one writer of the state, brought up to date first.

        The outermost block rereads what other processes saved since (:meth:`sync`), works
        on a copy of the stack and, as it ends, publishes the copy and saves the files of what
        the writes inside changed. A block that raises before a commit publishes nothing.
        Reentrant in this thread. A long operation computes outside it, from the state it read,
        and enters it only to apply: after the sync it checks that each section's inputs are
        unchanged and refuses a section whose inputs moved. Resolve records by id inside the
        block. Processes take no lock: of two that save the same section, the later save
        stands.
        """
        with self._lock:
            outer = self._open_writes == 0
            if outer:
                self.sync()
                self._here.draft = self._published.model_copy(deep=True)
            self._open_writes += 1
            try:
                yield
            except BaseException:
                if outer and not self._save_due:
                    self._here.draft = None
                raise
            finally:
                self._open_writes -= 1
                if outer:
                    self._publish()

    def _publish(self) -> None:
        """End the outermost write block: publish its copy and save what a commit changed."""
        draft: Stack | None = getattr(self._here, "draft", None)
        self._here.draft = None
        if draft is None:
            return
        self._published = draft
        if getattr(self._here, "pinned", None) is not None:
            self._here.pinned = draft
        self._save()

    @contextlib.contextmanager
    def reading(self) -> Iterator[None]:
        """For a read: the state brought up to date when no thread of this process writes it
        (one that does holds its latest already), then kept as it is for this thread until the
        block ends."""
        if self._lock.acquire(blocking=False):
            try:
                self.sync()
            finally:
                self._lock.release()
        held: Stack | None = getattr(self._here, "pinned", None)
        if held is None:
            self._here.pinned = self.state
        try:
            yield
        finally:
            if held is None:
                self._here.pinned = None

    def sync(self) -> bool:
        """Reread the state files another process saved since this job last read or wrote
        them, and publish what changed; whether the state changed. Inside a write block
        nothing is reread, so the block's own changes stand."""
        with self._lock:
            if self._open_writes:
                return False
            fresh = self.files.refreshed(self._published)
            if fresh is None:
                return False
            self._published = fresh
            self._saved_records = held_records(fresh)
        logger.info("Reread %s: another process saved it", self.layout.folder)
        return True

    def snapshot(self) -> Stack:
        """A copy of the state as it stands."""
        return self.state.model_copy(deep=True)

    def set_section(self, section_id: str, **fields: Any) -> bool:
        """The one door library code writes a section through: under :meth:`writing`, set
        *fields* on the section *section_id* as the state now stands, then :meth:`commit`.
        Checks only that the numbers written are finite (nothing written);
        False when nothing changed."""
        bad = [name for name, value in fields.items() if not _finite(value)]
        if bad:
            raise RefusedError(f"{section_id}: {', '.join(bad)} hold a non-finite number")
        with self.writing():
            record = self.state.by_id(section_id)
            if record is None:
                raise RefusedError(f"No section {section_id}")
            changed = False
            for name, value in fields.items():
                if getattr(record, name) != value:
                    setattr(record, name, value)
                    changed = True
            if changed:
                self.commit()
            return changed

    def commit(self) -> None:
        """The state was changed: save it. Inside :meth:`writing` the save waits for the
        outermost block to end; outside one it is made now."""
        with self._lock:
            self._save_due = True
            if self._open_writes == 0:
                self._save()

    def _save(self) -> None:
        """Save the state files a commit changed, then delete the deformation records the
        writes replaced that nothing still names (:mod:`langslice.job.folder.records`)."""
        if not self._save_due:
            return
        self._save_due = False
        if not self.persist:
            return
        state = self._published
        self.files.save(state)
        held = held_records(state)
        delete_replaced(self.layout, self._saved_records, held)
        self._saved_records = held

    def clear_stale_deformations(self) -> list[str]:
        """Drop deformations whose linear placement changed; commit; their ids.

        A write that moves the position, orientation, cutting angles or transform makes the
        deformation fitted on the old placement stale. Called after every write.
        """
        with self.writing():
            cleared = record_store.clear_stale(self.state)
            if cleared:
                self.commit()
        return cleared

    def close(self) -> None:
        """Finish the background writes (the pictures); the job stays usable."""
        self.views.flush()


def _finite(value: Any) -> bool:
    """Whether every number in *value* (a number, a sequence, a model or a mapping of them) is
    finite; anything that is not a number passes."""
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
