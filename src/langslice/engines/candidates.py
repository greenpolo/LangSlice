"""What every engine call of :mod:`langslice.engines` shares: the sections and candidate planes
it is given, the masks it takes, and the registrations and failed candidates it returns.
"""

from __future__ import annotations

import contextvars
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.plain import plain
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.activity import Work
from langslice.job.registration import Failed, Registration, Registrations

if TYPE_CHECKING:
    from langslice.job.section import Section


NO_MASK = "none"
SCRIPT_MASK = "script"


def section_mask(mask: Any, section: Section) -> tuple[str, np.ndarray | None]:
    """*mask* as a fit takes it: ``("none", None)`` for None, or a ``SectionMask`` of *section* or a
    fixed image grid array (bool, or weights in 0..1) as ``("script", its weights)``; else
    ``BAD_ARGUMENT``.
    """
    from langslice.job.masks import as_section_mask

    if mask is None:
        return NO_MASK, None
    return SCRIPT_MASK, np.asarray(as_section_mask(mask, section).weights, dtype=np.float32)


Plane = tuple[float | None, tuple[float, float] | None]


def sections_of(sections: Any) -> list[Section]:
    """*sections* (a ``Section`` or a list, all of one job) as a list; else ``BAD_ARGUMENT``."""
    from langslice.job.section import Section

    held = [sections] if isinstance(sections, Section) else list(sections)
    if not held or not all(isinstance(item, Section) for item in held):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "sections is a Section or a list of them (job.section(name), job.sections)",
        )
    jobs = {str(Path(item.reach.run.job.layout.folder).resolve()) for item in held}
    if len(jobs) > 1:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"the sections belong to {len(jobs)} jobs: call the engine once per job",
        )
    return held


def candidate_planes(at: Any) -> list[Plane]:
    """*at* as candidate planes: None (the section's own), a position or many
    (millimetres), ``(position_mm, (pitch_deg, yaw_deg))`` pairs, or atlas planes."""
    if at is None:
        return [(None, None)]
    from langslice.core.atlas.planes import AtlasPlanes

    if isinstance(at, AtlasPlanes):
        positions = np.broadcast_to(at.position_mm, at.batch_shape).reshape(-1)
        pitch = np.broadcast_to(at.pitch_deg, at.batch_shape).reshape(-1)
        yaw = np.broadcast_to(at.yaw_deg, at.batch_shape).reshape(-1)
        return [
            (float(mm), (float(p), float(y)))
            for mm, p, y in zip(positions.tolist(), pitch.tolist(), yaw.tolist(), strict=True)
        ]
    if isinstance(at, (int, float)):
        return [(float(at), None)]
    planes: list[Plane] = []
    for given in at if isinstance(at, Iterable) else [at]:
        item = plain(given)
        if isinstance(item, (int, float)):
            planes.append((float(item), None))
        elif isinstance(item, Sequence) and len(item) == 2:
            position, angles = item
            planes.append(
                (
                    None if position is None else float(position),
                    None if angles is None else (float(angles[0]), float(angles[1])),
                )
            )
        else:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "at is a position (mm), a list of them, (position_mm, (pitch, yaw)) pairs "
                f"or atlas planes; got {item!r}",
            )
    return planes


def candidates_of(
    sections: Any, planes: list[Plane] | Callable[[Section], list[Plane]]
) -> list[tuple[Section, float | None, Any]]:
    """Every ``(section, position_mm, angles)`` of *sections* at *planes* (or a callable giving
    each section its own), in the order of the sections and planes."""
    return [
        (section, position, angles)
        for section in sections_of(sections)
        for position, angles in (planes(section) if callable(planes) else planes)
    ]


def fit_each(
    sections: Any,
    planes: list[Plane] | Callable[[Section], list[Plane]],
    fit: Any,
    *,
    at_once: int = 1,
    engine: str | None = None,
    facts: Mapping[str, Any] | None = None,
) -> Registrations:
    """``fit(section, position_mm, angles)`` for every section at every plane (*planes*, or a
    callable giving each section its own): the registrations made, and each failed candidate with
    its refusal, in the order of the sections and planes.

    *at_once* candidates run together on threads (so the engine service's GPU slots fit a stack's
    sections side by side). A call of more than one candidate tells how far it is, a line per
    candidate on standard error. *engine* names the work in those lines (default: *fit*'s name);
    *facts* go on the call's ``work_start`` event (the estimate's numbers).
    """
    held = sections_of(sections)
    work = candidates_of(held, planes)
    name = engine or str(getattr(fit, "__qualname__", "engine")).split(".")[0]
    told = Work.start(name, "fit", held, len(work), **(facts or {}))
    lock = threading.Lock()
    ended = [0]

    def one(index: int) -> tuple[Registration | None, Failed | None]:
        section, position, angles = work[index]
        begun = time.monotonic()
        try:
            made: Registration | None = fit(section, position, angles)
            failed = None
            outcome = "done"
        except RefusedError as refusal:
            made, failed = None, Failed(section.id, position, angles, refusal)
            outcome = f"failed ({refusal.code})"
        with lock:
            ended[0] += 1
            done = ended[0]
        if len(work) > 1:
            seconds = time.monotonic() - begun
            tell(f"[{name}] {done}/{len(work)} {section.id} {outcome} in {seconds:.1f} s")
        told.step(section, outcome, done)
        return made, failed

    if at_once <= 1 or len(work) <= 1:
        results = [one(index) for index in range(len(work))]
    else:
        with ThreadPoolExecutor(min(at_once, len(work)), thread_name_prefix="fit") as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, one, index)
                for index in range(len(work))
            ]
        results = [future.result() for future in futures]
    refused = [failed for _, failed in results if failed is not None]
    told.end(failed=len(refused))
    return Registrations([made for made, _ in results if made is not None], refused)


def tell(line: str) -> None:
    """Write one progress line on standard error, flushed."""
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def for_section(value: Any, section: Section) -> Any:
    """*value*, or its entry for *section* when it is a dict of section ids; else none."""
    if isinstance(value, dict):
        return value.get(section.id)
    return value
