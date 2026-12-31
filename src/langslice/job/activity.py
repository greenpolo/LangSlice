"""What the library runs, told to each brain's log for the LangSlice window."""

from __future__ import annotations

import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import JsonValue

from langslice.job.folder.events import WorkEnd, WorkStart, WorkStep

if TYPE_CHECKING:
    from langslice.job.folder.layout import JobLayout
    from langslice.job.section import Section


def _layout(section: Section) -> JobLayout:
    return section.reach.run.job.layout


def _by_brain(sections: Sequence[Section]) -> list[tuple[JobLayout, list[str]]]:
    held: dict[str, tuple[JobLayout, list[str]]] = {}
    for section in sections:
        layout = _layout(section)
        held.setdefault(str(layout.folder), (layout, []))[1].append(section.id)
    return list(held.values())


@dataclass
class Work:
    """One engine or search call, logged to each brain's events for the LangSlice window."""

    engine: str
    kind: str
    sections: Sequence[Section]
    total: int
    call: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    done: int = 0

    @classmethod
    def start(
        cls, engine: str, kind: str, sections: Sequence[Section], total: int, **facts: JsonValue
    ) -> Work:
        """Tell that *engine* starts a *kind* call of *total* candidates over *sections*, with
        *facts* (an estimate's numbers, :class:`WorkStart`'s ``estimate_*``) on its line."""
        work = cls(engine, kind, sections, total)
        for layout, ids in _by_brain(sections):
            line = {
                "call": work.call,
                "engine": engine,
                "work": kind,
                "sections": tuple(dict.fromkeys(ids)),
                "total": total,
                "argv0": str(sys.argv[0]) if sys.argv else "",
            }
            layout.log(WorkStart.model_validate({**facts, **line}))
        return work

    def step(self, section: Section, outcome: str, done: int) -> None:
        """Tell that candidate *done* of the call (on *section*) ended with *outcome*."""
        self.done = done
        _layout(section).log(
            WorkStep(
                call=self.call,
                engine=self.engine,
                section=section.id,
                outcome=outcome,
                done=done,
                total=self.total,
            )
        )

    def end(self, *, failed: int = 0) -> None:
        """Tell that the call ended, *failed* of its candidates refused."""
        for layout, _ids in _by_brain(self.sections):
            layout.log(
                WorkEnd(
                    call=self.call,
                    engine=self.engine,
                    done=self.done,
                    total=self.total,
                    failed=failed,
                )
            )
