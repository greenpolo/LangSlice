"""What every engine call of :mod:`langslice.engines` shares: the sections and candidate planes
it is given, the masks it takes, and the batch of proposals and failed candidates it returns.
"""

from __future__ import annotations

import contextvars
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.plain import plain
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.activity import Work
from langslice.job.proposals import Failed, Proposals

if TYPE_CHECKING:
    from langslice.job.proposal import Proposal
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
) -> Proposals:
    """``fit(section, position_mm, angles)`` for every section at every plane (*planes*, or a
    callable giving each section its own): the proposals made, and each failed candidate with its
    refusal, in the order of the sections and planes.

    *at_once* candidates run together on threads (so the engine service's GPU slots fit a stack's
    sections side by side). A call of more than one candidate tells how far it is
    (:class:`Progress`) and keeps each proposal in a folder, which ``Proposals.load(path, job)``
    reads while the rest still run. *engine* names the work in those lines (default: *fit*'s name);
    *facts* go on the call's ``work_start`` event (the estimate's numbers).
    """
    held = sections_of(sections)
    work = candidates_of(held, planes)
    progress = Progress.start(held, len(work), fit, engine)
    told = Work.start(progress.engine, "fit", held, len(work), **(facts or {}))

    def one(index: int) -> tuple[Proposal | None, Failed | None]:
        section, position, angles = work[index]
        begun = time.monotonic()
        try:
            made: Proposal | None = fit(section, position, angles)
            failed = None
            outcome = "done"
        except RefusedError as refusal:
            made, failed = None, Failed(section.id, position, angles, refusal)
            outcome = f"failed ({refusal.code})"
        done = progress.step(index, section.id, outcome, time.monotonic() - begun, made, failed)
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
    refused = tuple(failed for _, failed in results if failed is not None)
    told.end(failed=len(refused))
    return Proposals(tuple(made for made, _ in results if made is not None), refused)


@dataclass(frozen=True)
class _Kept:
    """How much of ``logs/partial`` a call over several candidates leaves when it starts.

    Earlier calls' folders are kept newest first while they hold at most *most_bytes* in all;
    an older one goes, unless a file in it is younger than *in_use_s*, since a call still running
    may be writing it. A deformation proposal is about 53 MB, so a call over a 26-section stack
    keeps about 1.4 GB, and without a bound the folder grows by that with every call.
    """

    most_bytes: int = 4 << 30
    in_use_s: float = 6 * 3600.0


KEPT = _Kept()


@dataclass
class Progress:
    """How far an engine call over several candidates is: a line per candidate on standard error
    (flushed), and each proposal kept once in ``logs/partial/<engine>-<time>/`` of the job folder,
    whose older folders are let go past :data:`KEPT`; submit removes them all.
    """

    engine: str
    total: int
    path: Path | None
    done: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def start(
        cls, sections: list[Section], total: int, fit: Any, name: str | None = None
    ) -> Progress:
        """The progress of a call of *fit* over *total* candidates (none kept for one)."""
        engine = name or str(getattr(fit, "__qualname__", "engine")).split(".")[0]
        if total <= 1:
            return cls(engine, total, None)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        folder = sections[0].reach.run.job.layout.partial_dir
        _let_go(folder)
        path = folder / f"{engine}-{stamp}"
        tell(
            f"[{engine}] {total} candidates; the ones done so far are kept in {path}"
            " (Proposals.load(path, job) reads them while the rest run)"
        )
        return cls(engine, total, path)

    def step(
        self,
        index: int,
        section: str,
        outcome: str,
        seconds: float,
        made: Proposal | None,
        failed: Failed | None,
    ) -> int:
        """Tell that candidate *index* ended and keep what it made; how many have ended."""
        if self.path is not None:
            Proposals(() if made is None else (made,), () if failed is None else (failed,)).save(
                self.path / f"{index:05d}.pkl"
            )
        with self.lock:
            self.done += 1
            done = self.done
        if self.path is not None:
            tell(f"[{self.engine}] {done}/{self.total} {section} {outcome} in {seconds:.1f} s")
        return done


def _let_go(folder: Path) -> None:
    """Remove the folders of earlier calls in *folder* that :data:`KEPT` does not keep."""
    now = time.time()
    held: list[tuple[float, int, Path]] = []
    try:
        calls = [path for path in folder.iterdir() if path.is_dir()]
    except OSError:
        return
    for path in calls:
        try:
            files = [entry.stat() for entry in path.iterdir() if entry.is_file()]
            newest = max((one.st_mtime for one in files), default=path.stat().st_mtime)
        except OSError:
            continue
        held.append((newest, sum(one.st_size for one in files), path))
    total = 0
    for newest, size, path in sorted(held, key=lambda one: one[0], reverse=True):
        total += size
        if total > KEPT.most_bytes and now - newest > KEPT.in_use_s:
            shutil.rmtree(path, ignore_errors=True)


def tell(line: str) -> None:
    """Write one progress line on standard error, flushed."""
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def for_section(value: Any, section: Section) -> Any:
    """*value*, or its entry for *section* when it is a dict of section ids; else none."""
    if isinstance(value, dict):
        return value.get(section.id)
    return value
