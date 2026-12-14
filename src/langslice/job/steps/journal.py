"""The journal: what each write left in the section histories.

One pattern: ``before = job.snapshot()`` before a write, then
``job.commit(before)`` once it succeeded: a line in the history of each
section the write changed (:mod:`langslice.job.steps.history`), then the
checkpoint. A script puts a section's earlier registration back through its
history (``section.undo()``, :mod:`langslice.library.history`).

:class:`Journal` is the job's ``journal``. It numbers the writes (the
number is read back from the histories, so a reopened job goes on from where
the folder stands), writes the history lines and keeps the registrations the
writes numbered; the live sync with the files, the lock and the checkpoint
are the job's (:mod:`langslice.job.job`).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable

from langslice.core.jsonable import JsonObject
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.job.folder.lock import FolderLock
from langslice.job.state_file import stack_from_json
from langslice.job.steps.history import (
    HOST,
    Row,
    SectionHistories,
    registration_key,
    section_row,
)


class Journal:
    """The history lines and write numbers of one job.

    Parameters
    ----------
    state
        The stack the job registers (changed in place, never replaced).
    histories
        The section histories the lines go to.
    lock
        The job folder's write lock.
    persist
        False: nothing is written (a dry run).
    """

    def __init__(
        self,
        state: Stack,
        histories: SectionHistories,
        lock: FolderLock,
        *,
        persist: bool,
    ) -> None:
        self.registered: list[tuple[int, str, int]] = []
        self._next: int | None = None
        self._open = 0
        self._held_step: int | None = None
        self._state = state
        self._histories = histories
        self._lock = lock
        self._persist = persist

    @property
    def last_step(self) -> int:
        """The number of the latest write the histories hold (0: the opening)."""
        return self._numbered() - 1

    def forget(self) -> None:
        """Read the write number from the histories again: another writer
        appended to them."""
        self._next = None

    def _numbered(self) -> int:
        if self._next is None:
            seen = (
                row.step
                for section in self._state.slices
                for row in self._histories.rows(section.id)
            )
            self._next = max(seen, default=0) + 1
        return self._next

    def open_write(self) -> None:
        """Enter a block of writes that share one number (the job's
        :meth:`~langslice.job.job.Job.writing`); blocks nest, and the outermost
        one sets the number at its first line."""
        self._open += 1

    def close_write(self) -> None:
        """Leave a block that :meth:`open_write` entered."""
        self._open -= 1
        if self._open == 0:
            self._held_step = None

    def registered_since(self, mark: int) -> dict[str, int]:
        """The registration each section holds after this thread's writes
        since ``len(journal.registered)`` was *mark*, by section."""
        me = threading.get_ident()
        return {
            section: number for thread, section, number in self.registered[mark:] if thread == me
        }

    def record(self, before: JsonObject, by: str, *, step: int | None = None) -> None:
        """Append a history line for each section changed since *before*
        and delete the record folders no line names.

        *step* joins the lines to that write (:meth:`amend`); None numbers a
        new one.
        """
        if step is None and self._held_step is not None:
            step = self._held_step
        if step is None:
            step = self._numbered()
            self._next = step + 1
            if self._open:
                self._held_step = step
        then_state = stack_from_json(before)
        changed: list[str] = []
        for section in self._state.slices:
            if self._record_section(then_state, section, step=step, by=by):
                changed.append(section.id)
        self._collect_records(changed)

    def amend(self, before: JsonObject, by: str) -> None:
        """Record a change that belongs to the last write: its lines carry
        that write's number (a new one when nothing was written yet). Call it
        inside the job's write lock.

        Parameters
        ----------
        before
            The state before the change, as ``Job.snapshot`` gives it.
        by
            The tool that made it.
        """
        last = self.last_step
        self.record(before, by, step=last if last > 0 else None)

    def _collect_records(self, section_ids: Iterable[str]) -> None:
        """Delete the record folders of these sections that no line names."""
        if not self._persist:
            return
        for section_id in section_ids:
            section = self._state.by_id(section_id)
            if section is not None:
                self._histories.collect_records(section)

    def _record_section(
        self,
        then_state: Stack,
        section: Section,
        *,
        step: int,
        by: str,
    ) -> bool:
        """Append a section's lines for one write; whether the write changed it."""
        old_section = then_state.by_id(section.id)
        if old_section is None:
            return False
        row_then, row_now = section_row(old_section), section_row(section)
        if row_then == row_now:
            return False
        if not self._persist:
            return True
        replaced = registration_key(then_state, old_section) != (
            registration_key(self._state, section)
        )
        self._line_before(then_state, old_section, step, replaced)
        self._line_after(section, step=step, by=by, replaced=replaced)
        return True

    def _line_before(
        self,
        then_state: Stack,
        old_section: Section,
        step: int,
        replaced: bool,
    ) -> None:
        """Make sure a line holds the section as it was before a write.

        It is the section's last line, unless no line holds its state then
        (an edit from outside, a history that starts here) or the write
        replaces a registration never numbered: then a ``host`` line of
        that state is appended first, numbering its registration when it
        is replaced.
        """
        rows = self._histories.rows(old_section.id)
        head: Row | None = rows[-1] if rows else None
        key_then = registration_key(then_state, old_section)
        unnumbered = (
            replaced
            and key_then is not None
            and self._histories.number(old_section.id, key_then) is None
        )
        if head is not None and head.section == section_row(old_section) and not unnumbered:
            return
        self._histories.append(then_state, old_section, step=step, by=HOST, numbered=replaced)

    def _line_after(self, section: Section, *, step: int, by: str, replaced: bool) -> None:
        """Append the line a write left a section with.

        A registration it newly numbered is noted in :attr:`registered`.
        """
        line = self._histories.append(self._state, section, step=step, by=by, numbered=replaced)
        if replaced and line.registration is not None:
            self.registered.append((threading.get_ident(), section.id, line.registration))

    def number_registration(self, section: Section) -> int | None:
        """Return the number of the registration a section holds.

        One never numbered is numbered now, by a ``host`` line. Call it
        inside the job's write lock.

        Parameters
        ----------
        section
            The section as it stands.

        Returns
        -------
        int or None
            None while it holds none (or for a job that writes nothing).
        """
        number = self._histories.registration_number(self._state, section)
        if number is not None or not self._persist:
            return number
        if registration_key(self._state, section) is None:
            return None
        line = self._histories.append(
            self._state, section, step=max(self.last_step, 0), by=HOST, numbered=True
        )
        return line.registration

    def record_opening(self) -> None:
        """Append each section's opening line: by ``host``, write 0."""
        if not self._persist:
            return
        with self._lock.held():
            for section in self._state.slices:
                self._histories.append(self._state, section, step=0, by=HOST, numbered=False)
