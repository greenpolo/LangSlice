"""The job: one stack's state and everything that keeps it consistent."""

from __future__ import annotations

import contextlib
import logging
import math
import numbers
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.refusal import RefusalCode, RefusedError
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
    write_job_file,
)
from langslice.job.folder.records import delete_replaced, held_records
from langslice.job.gate import StateGate
from langslice.job.host_inputs import (
    apply_host_inputs,
    changed_inputs,
    check_damaged_regions,
    host_damaged_ids,
    inputs_changed,
)
from langslice.job.settings.spec import JobSpec
from langslice.job.stack_files import StackFiles, stack_to_json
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
            SectionRecord(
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


class Job:
    """One stack being registered: its state, its rules and its files.

    Build one with :meth:`open` (resume or ingest, then the first save) or :meth:`load`;
    *files* are the folder's state files as they were read (None: none were, and the first
    save writes every file). *persist* False: the job writes nothing at all. *views* is the
    store of the pictures the model was shown (None makes one), *workspace* what the job's
    sections and atlas are read through.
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
        self.state = state
        self.spec = spec
        self.layout = layout
        self.persist = persist
        self.gate = StateGate()
        self.host_damaged = frozenset(host_damaged_ids(spec))
        self.picture_cap: int | None = None
        self.files = files if files is not None else StackFiles(layout)
        self.resumed = False
        self.views: ViewStore = views if views is not None else ViewStore(layout)
        self.workspace: Workspace | None = None
        self._deformations: record_store.RecordStore | None = None
        self._open_writes = 0
        self._save_due = False
        self._saved_records = held_records(layout, state)
        if workspace is not None:
            self.workspace = workspace
            if workspace.job_folder is None:
                workspace.job_folder = str(layout.folder)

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
        nothing in the folder. A resume whose spec supplies other ``inputs`` than the state
        was made from is refused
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
        if workspace.job_folder is None:
            workspace.job_folder = str(layout.folder)
        files = StackFiles(layout)
        state = None
        resumed = False
        if spec.resume:
            state = files.load()
            changed = [] if state is None else changed_inputs(state.spec, spec)
            if changed:
                raise inputs_changed(layout.folder, changed)
        write_job_file(layout, spec=spec.to_dict())
        if state is not None:
            resumed = True
            workspace.progress(f"[ingest] resuming from {layout.folder}")
            state.spec = spec.to_dict()
            state.image_folder = str(images)
            state.submitted = False
        else:
            state = ingest(spec, workspace)
            apply_host_inputs(state, spec)
            check_damaged_regions(state, spec, workspace)
        section_images.ensure_opening(workspace, layout, state)
        job = cls(state, spec, layout=layout, files=files, workspace=workspace)
        job.resumed = resumed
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
                job._write_opening_if_writable()
        return job

    def _write_opening_if_writable(self) -> None:
        """:meth:`_write_opening`, kept in memory where the folder refuses it."""
        try:
            self._write_opening()
        except PermissionError as exc:
            logger.warning(
                "%s cannot be written (%s); the opening images are kept in memory",
                self.layout.folder,
                exc.strerror,
            )

    def _write_opening(self) -> None:
        """Save the state with the opening images made, as it now stands; nothing if none."""
        workspace = self.workspace
        assert workspace is not None
        with self.writing():
            if section_images.ensure_opening(workspace, self.layout, self.state):
                self.commit()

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

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        """Be this process's one writer of the state, brought up to date first.

        The outermost block rereads what other processes saved since (:meth:`sync`), and as
        it ends saves the files of what the writes inside changed (also when it raises after
        a commit): reentrant in this thread. A long operation computes outside it, from the
        state it read, and enters it only to apply: after the sync it checks that each
        section's inputs are unchanged and refuses a section whose inputs moved
        (``STALE_INPUT``). A section reread is a new record object: resolve records by id
        inside the block. Processes take no lock: of two that save the same section, the
        later save stands.
        """
        with self.gate.held():
            self.sync()
            self._open_writes += 1
            try:
                yield
            finally:
                self._open_writes -= 1
                if self._open_writes == 0:
                    self._save()

    @contextlib.contextmanager
    def reading(self) -> Iterator[None]:
        """For a read: the state brought up to date when no other thread of this process
        holds it (one that does holds its latest already), then read beside this process's
        other reads; only a thread that writes is kept out."""
        with self.gate.alone_if_free() as alone:
            if alone:
                self.sync()
        with self.gate.shared():
            yield

    def sync(self) -> bool:
        """Reread the state files another process saved since this job last read or wrote
        them; whether the state changed. Inside a write block nothing is reread, so the
        block's own changes stand."""
        if self._open_writes:
            return False
        if not self.files.refresh(self.state):
            return False
        self._saved_records = held_records(self.layout, self.state)
        logger.info("Reread %s: another process saved it", self.layout.folder)
        return True

    def snapshot(self) -> dict[str, Any]:
        """The state as it stands, in its JSON form: what a write that fails part way puts
        back."""
        return stack_to_json(self.state)

    def set_section(self, section_id: str, **fields: Any) -> bool:
        """The one door library code writes a section through: under :meth:`writing`, set
        *fields* on the section *section_id* as the state now stands, then :meth:`commit`.
        Checks only that the numbers written are finite (``BAD_ARGUMENT``, nothing written);
        False when nothing changed."""
        bad = [name for name, value in fields.items() if not _finite(value)]
        if bad:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"{section_id}: {', '.join(bad)} hold a non-finite number"
            )
        with self.writing():
            record = self.state.by_id(section_id)
            if record is None:
                raise RefusedError(RefusalCode.NOT_FOUND, f"No section {section_id}")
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
        with self.gate.held():
            self._save_due = True
            if self._open_writes == 0:
                self._save()

    def _save(self) -> None:
        """Save the state files a commit changed, each landmark pair's ``stale`` mark brought
        up to date first, then delete the deformation records the writes replaced that
        nothing still names (:mod:`langslice.job.folder.records`)."""
        if not self._save_due:
            return
        self._save_due = False
        _mark_stale_landmarks(self.state)
        if not self.persist:
            return
        self.files.save(self.state)
        held = held_records(self.layout, self.state)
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


def _mark_stale_landmarks(state: Stack) -> None:
    """Bring each landmark pair's ``stale`` mark up to date with its section's placement."""
    from langslice.core.geometry.landmarks import stale

    for section in state.slices:
        if section.landmarks is not None:
            pairs = tuple(
                pair.model_copy(update={"stale": stale(state, section, pair)})
                for pair in section.landmarks.pairs
            )
            section.landmarks = section.landmarks.model_copy(update={"pairs": pairs})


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
