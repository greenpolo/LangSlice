"""The job: one stack's state and everything that keeps it consistent."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import threading
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from langslice.core.jsonable import to_jsonable
from langslice.core.refusal import RefusedError
from langslice.core.sections.discovery import section_files
from langslice.core.space import as_plane
from langslice.core.stack import legacy, record_store
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack, initial_positions
from langslice.job.folder import recent
from langslice.job.folder.events import JobOpen
from langslice.job.folder.layout import (
    JobLayout,
    check_owner,
    locate_job_folder,
    read_job_file,
    write_job_file,
)
from langslice.job.host_inputs import (
    apply_host_inputs,
    changed_inputs,
    check_damaged_regions,
    host_damaged_ids,
    inputs_changed,
)
from langslice.job.settings.spec import JobSpec
from langslice.job.stack_files import StackFiles, delete_replaced, held_records
from langslice.job.views import ViewStore

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)


def ingest(spec: JobSpec, workspace: Workspace) -> Stack:
    """The stack of the image folder's sections, each at ABBA's initial position
    (``start_mm`` plus its index times the interval, clamped to the atlas)."""
    names = list(section_files(workspace.image_folder, workspace.images))
    if not names:
        raise ValueError(f"No slice images found in {workspace.image_folder}")
    low, high = workspace.position_range
    places = initial_positions(len(names), (low, high), spec.start_mm, spec.interval_mm)
    sections = [
        SectionRecord(id=name, index_corrected=index, position_mm=round(places[index], 4))
        for index, name in enumerate(names)
    ]
    note = (
        f"ingest: {len(names)} sections, atlas {spec.atlas} ({spec.plane}) spans "
        f"{low:.2f}-{high:.2f} mm; initial positions {places[0]:.2f} to {places[-1]:.2f} mm"
    )
    workspace.progress(f"[ingest] {len(names)} sections from {workspace.image_folder}")
    return Stack(atlas=spec.atlas, plane=as_plane(spec.plane), slices=sections, notes=[note])


def _layout(folder: str | os.PathLike[str], workspace: Workspace) -> JobLayout:
    """The job folder's layout; refused when it holds another image folder's job."""
    images = Path(os.path.abspath(workspace.image_folder))
    layout = JobLayout(Path(os.path.abspath(folder)), images)
    check_owner(layout)
    if workspace.job_folder is None:
        workspace.job_folder = str(layout.folder)
    return layout


def _finite(value: object) -> bool:
    """Whether every number in *value* (a number, an array, a model or a container) is finite."""
    held: object = value.model_dump() if isinstance(value, BaseModel) else value
    try:
        json.dumps(to_jsonable(held), allow_nan=False)
    except ValueError:
        return False
    return True


class _Here(threading.local):
    draft: Stack | None = None
    pinned: Stack | None = None


class Job:
    """One stack being registered: its state, its rules and its files. It publishes one stack
    (:attr:`state`) and never changes it in place: a write block works on a copy and publishes
    it on a commit; a read block keeps the stack it began with. *persist* False writes nothing.
    """

    def __init__(
        self,
        state: Stack,
        spec: JobSpec,
        *,
        layout: JobLayout,
        files: StackFiles | None = None,
        persist: bool = True,
        workspace: Workspace | None = None,
    ) -> None:
        self._published = state
        self.spec = spec
        self.layout = layout
        self.persist = persist
        self.host_damaged = frozenset(host_damaged_ids(spec))
        self.picture_cap: int | None = None
        self.files = files if files is not None else StackFiles(layout)
        self.views = ViewStore(layout, persist=persist)
        self.workspace = workspace
        self.deformations = record_store.RecordStore(layout.deformable_dir)
        self._lock = threading.RLock()
        self._here = _Here()
        self._save_due = False
        self._saved_records = held_records(state)

    @property
    def state(self) -> Stack:
        """The stack as this thread sees it: its write block's copy, its read block's stack,
        else the one published now."""
        return self._here.draft or self._here.pinned or self._published

    @property
    def folder(self) -> Path:
        """The job folder."""
        return self.layout.folder

    @classmethod
    def open(
        cls, spec: JobSpec, workspace: Workspace, *, folder: str | os.PathLike[str] | None = None
    ) -> Job:
        """Open the job folder (default :func:`locate_job_folder`), resume (``spec.resume``) or
        ingest, and save; refused before any write for another image folder's job, another
        format (``ValueError``) or a resume with other ``inputs`` (:class:`InputsChanged`)."""
        if folder is None:
            folder = locate_job_folder(
                workspace.image_folder, spec.job_dir, emit=workspace.progress
            )
        layout = _layout(folder, workspace)
        layout.ensure()
        files = StackFiles(layout, functools.partial(legacy.anchored, workspace=workspace))
        state = files.load() if spec.resume else None
        if state is not None:
            changed = changed_inputs((read_job_file(layout) or {}).get("spec"), spec)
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
            legacy.anchored(state, workspace)
            check_damaged_regions(state, spec, workspace)
        job = cls(state, spec, layout=layout, files=files, workspace=workspace)
        job.commit()
        layout.log(JobOpen(resumed=resumed))
        recent.remember(layout.folder, layout.image_folder, spec.atlas)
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
        """Open an existing job folder as it stands, writing nothing until its first write;
        ``FileNotFoundError`` without state, ``ValueError`` for another format or image folder."""
        layout = _layout(folder, workspace)
        files = StackFiles(layout, functools.partial(legacy.anchored, workspace=workspace))
        state = files.load()
        if state is None:
            raise FileNotFoundError(f"No job state in {layout.folder}")
        return cls(state, spec, layout=layout, files=files, persist=persist, workspace=workspace)

    @contextlib.contextmanager
    def writing(self) -> Generator[None]:
        """Be this process's one writer: the outermost block rereads what other processes saved
        (:meth:`sync`), works on a copy and, as it ends, publishes and saves it when a commit
        was made in it. Reentrant in this thread. A long operation computes outside, then
        enters to apply, refusing a section whose inputs moved."""
        with self._lock:
            if self._here.draft is not None:
                yield
                return
            self.sync()
            self._here.draft = self._published.model_copy(deep=True)
            try:
                yield
            finally:
                draft, self._here.draft = self._here.draft, None
                if self._save_due:
                    self._published = draft
                    if self._here.pinned is not None:
                        self._here.pinned = draft
                    self._save()

    @contextlib.contextmanager
    def reading(self) -> Generator[None]:
        """For a read: the state brought up to date when no thread writes it, then kept as it
        is for this thread until the block ends."""
        if self._lock.acquire(blocking=False):
            try:
                self.sync()
            finally:
                self._lock.release()
        outer = self._here.pinned is None
        if outer:
            self._here.pinned = self.state
        try:
            yield
        finally:
            if outer:
                self._here.pinned = None

    def sync(self) -> bool:
        """Reread what another process saved since this job last read or wrote, and publish it;
        whether the state changed. Inside a write block nothing is reread."""
        with self._lock:
            if self._here.draft is not None:
                return False
            fresh = self.files.refreshed(self._published)
            if fresh is None:
                return False
            self._published = fresh
            self._saved_records = held_records(fresh)
        logger.info("Reread %s: another process saved it", self.layout.folder)
        return True

    def set_section(self, section_id: str, **fields: object) -> bool:
        """Set *fields* on section *section_id* in one write; refused for a non-finite number;
        whether anything changed."""
        bad = [name for name, value in fields.items() if not _finite(value)]
        if bad:
            raise RefusedError(f"{section_id}: {', '.join(bad)} hold a non-finite number")
        with self.writing():
            record = self.state.by_id(section_id)
            if record is None:
                raise RefusedError(f"No section {section_id}")
            changed = [name for name, value in fields.items() if getattr(record, name) != value]
            for name in changed:
                setattr(record, name, fields[name])
            if changed:
                self.commit()
            return bool(changed)

    def commit(self) -> None:
        """The state was changed: save it when the outermost write block ends (now, outside
        one)."""
        with self._lock:
            self._save_due = True
            if self._here.draft is None:
                self._save()

    def _save(self) -> None:
        """Save the files a commit changed, then delete the records it replaced that nothing
        still names (:func:`delete_replaced`)."""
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
        """Drop the deformations whose linear placement changed, in one write; their ids."""
        with self.writing():
            cleared = record_store.clear_stale(self.state)
            if cleared:
                self.commit()
        return cleared
