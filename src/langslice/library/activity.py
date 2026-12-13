"""What the library runs, told to each brain's log for the LangSlice window.

An agent does most of its work in scripts, which the window cannot see. So the
library's building blocks say what they run, whichever door called them: an
engine or a stack search starting over its sections (``work_start``), each
section an engine finishes (``work_step``) and the call's end (``work_end``),
each a line in the ``logs/events.jsonl`` of every brain the call touches, with
the call's id, the engine and the running script (``argv0``). The window
animates them (a search's band on the cutting axis, a warp's grid, a fit's
borders settling).

Telling is an append to a file of the brain's own; a write that fails is
dropped (:meth:`langslice.job.folder.layout.JobLayout.log_event`), so it never
stops or slows the work it reports.
"""

from __future__ import annotations

import functools
import sys
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

import numpy as np

if TYPE_CHECKING:
    from langslice.job.folder.layout import JobLayout
    from langslice.library.section import Section

P = ParamSpec("P")
R = TypeVar("R")


def _layout(section: Section) -> JobLayout | None:
    """The job folder of *section*'s brain; None for a stand-in without one."""
    try:
        return section.reach.run.job.layout
    except AttributeError:
        return None


def _by_brain(sections: Sequence[Section]) -> list[tuple[JobLayout, list[str]]]:
    held: dict[str, tuple[JobLayout, list[str]]] = {}
    for section in sections:
        layout = _layout(section)
        if layout is not None:
            held.setdefault(str(layout.folder), (layout, []))[1].append(section.id)
    return list(held.values())


@dataclass
class Work:
    """One engine or search call as the window sees it (see the module text)."""

    engine: str
    kind: str
    sections: Sequence[Section]
    total: int
    call: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    done: int = 0

    @classmethod
    def start(
        cls, engine: str, kind: str, sections: Sequence[Section], total: int, **facts: Any
    ) -> Work:
        """Tell that *engine* starts a *kind* call (``fit``, ``warp``,
        ``search``) of *total* candidates over *sections*; *facts* ride along
        (the candidate depths and angles of a search)."""
        work = cls(engine, kind, sections, total)
        for layout, ids in _by_brain(sections):
            layout.log_event(
                "work_start",
                call=work.call,
                engine=engine,
                work=kind,
                sections=list(dict.fromkeys(ids)),
                total=total,
                argv0=str(sys.argv[0]) if sys.argv else "",
                **facts,
            )
        return work

    def step(self, section: Section, outcome: str, done: int) -> None:
        """Tell that candidate *done* of the call (on *section*) ended with *outcome*."""
        self.done = done
        layout = _layout(section)
        if layout is None:
            return
        layout.log_event(
            "work_step",
            call=self.call,
            engine=self.engine,
            section=section.id,
            outcome=outcome,
            done=done,
            total=self.total,
        )

    def end(self, *, failed: int = 0) -> None:
        """Tell that the call ended, *failed* of its candidates refused."""
        for layout, _ids in _by_brain(self.sections):
            layout.log_event(
                "work_end",
                call=self.call,
                engine=self.engine,
                done=self.done,
                total=self.total,
                failed=failed,
            )


_TELLING: ContextVar[bool] = ContextVar("langslice_telling_work", default=False)


def _span(value: Any) -> dict[str, Any]:
    """The candidate positions a search was given, as the window draws them:
    their count and their least and greatest, in mm."""
    try:
        held = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return {}
    held = held[np.isfinite(held)]
    if not held.size:
        return {}
    return {
        "positions": int(np.unique(np.round(held, 4)).size),
        "from_mm": round(float(held.min()), 4),
        "to_mm": round(float(held.max()), 4),
    }


def reported(engine: str, kind: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Tell the window when a stack call of *engine* (its first argument, the
    sections) starts and ends; a call made inside another reported call is
    part of it and tells nothing of its own."""

    def wrap(function: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(function)
        def told(*args: P.args, **kwargs: P.kwargs) -> R:
            if _TELLING.get() or not args:
                return function(*args, **kwargs)
            sections = list(cast("Sequence[Section]", args[0]))
            facts = _span(kwargs.get("positions_mm"))
            angles = kwargs.get("angles")
            if isinstance(angles, Sequence):
                facts["angles"] = len(angles)
            work = Work.start(engine, kind, sections, len(sections), **facts)
            token = _TELLING.set(True)
            try:
                result = function(*args, **kwargs)
            except BaseException:
                work.end(failed=len(sections))
                raise
            finally:
                _TELLING.reset(token)
            work.done = len(sections)
            work.end()
            return result

        return told

    return wrap
