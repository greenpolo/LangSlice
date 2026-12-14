"""What every engine call of :mod:`langslice.engines` shares: the sections
and candidate planes it is given, the masks it takes, and the batch of
proposals and failed candidates it returns."""

from __future__ import annotations

import contextvars
import sys
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.fits.inputs import NO_MASK, SCRIPT_MASK
from langslice.core.plain import plain
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.library.activity import Work
from langslice.library.proposals import Failed, Proposals

if TYPE_CHECKING:
    from langslice.core.stack.section import Section as SectionRecord
    from langslice.library.proposal import Proposal
    from langslice.library.section import Reach, Section


def section_mask(mask: Any, section: Section) -> tuple[str, np.ndarray | None]:
    """*mask* as a fit takes it: ``("none", None)`` for None, or a
    :class:`~langslice.library.masks.SectionMask` of *section* or a fit-grid
    array (bool, or weights in 0..1, 1 compared) as ``("script", its
    weights)``. Anything else is ``BAD_ARGUMENT``."""
    from langslice.library.masks import as_section_mask

    if mask is None:
        return NO_MASK, None
    return SCRIPT_MASK, np.asarray(as_section_mask(mask, section).weights, dtype=np.float32)


def atlas_left_out(
    reach: Reach,
    record: SectionRecord,
    atlas_mask: Any,
    position_mm: float | None = None,
    angles: Any = None,
) -> np.ndarray | None:
    """A script's :class:`~langslice.library.masks.AtlasMask` (or a bool
    array on the section's native atlas plane, True compared) as the native
    plane pixels a fit leaves out, worked out at the plane the fit runs at
    (*position_mm*, *angles*; None for the section's own); None for none."""
    from langslice.library.masks import AtlasMask
    from langslice.library.section import section_of

    if atlas_mask is None:
        return None
    section = section_of(reach, record)
    if isinstance(atlas_mask, np.ndarray):
        atlas_mask = AtlasMask.from_array(section, atlas_mask)
    if not isinstance(atlas_mask, AtlasMask):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "atlas_mask is an AtlasMask, a bool array on the native atlas plane, or None",
        )
    planes = None
    if position_mm is not None or angles is not None:
        from langslice.core.atlas.planes import AtlasPlanes

        pitch, yaw = record.angles if angles is None else angles
        planes = AtlasPlanes.at(
            reach.run.workspace.atlas,
            reach.run.state.plane,
            record.position_mm if position_mm is None else float(position_mm),
            float(pitch),
            float(yaw),
        )
    return ~atlas_mask.on(section, planes)


Plane = tuple[float | None, tuple[float, float] | None]


def sections_of(sections: Any) -> list[Section]:
    """*sections* (a ``Section`` or a list of them, all of one job) as a
    list; anything else is ``BAD_ARGUMENT``: one engine call fits one job's
    sections (a filename names a section within its job)."""
    from pathlib import Path

    from langslice.library.section import Section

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


def fit_each(
    sections: Any,
    planes: list[Plane],
    fit: Any,
    *,
    at_once: int = 1,
) -> Proposals:
    """``fit(section, position_mm, angles)`` for every section at every plane:
    the proposals made, and each candidate refused with its refusal, in the
    order of the sections and planes.

    *at_once* candidates run together on threads (an engine whose fit waits
    on the engine service, so the service's GPU slots fit a stack's sections
    side by side rather than one after another). A call of more than one
    candidate tells how far it is as it goes (:class:`Progress`): a line on
    standard error as each candidate ends, and each candidate's proposal kept
    in a folder it names first, which ``Proposals.load(path, job)`` reads
    while the rest still run."""
    held = sections_of(sections)
    work = [(section, position, angles) for section in held for position, angles in planes]
    progress = Progress.start(held, len(work), fit)
    told = Work.start(progress.engine, "fit", held, len(work))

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


@dataclass
class Progress:
    """How far an engine call over several candidates is: it writes a line
    per candidate to standard error (flushed, so a log shows it at once) and
    keeps each candidate's proposal, once, as its own file in the folder
    ``logs/partial/<engine>-<time>/`` of the job folder."""

    engine: str
    total: int
    path: Path | None
    done: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def start(cls, sections: list[Section], total: int, fit: Any) -> Progress:
        """The progress of a call of *fit* over *total* candidates; nothing is
        told or kept for a single candidate."""
        engine = str(getattr(fit, "__qualname__", "engine")).split(".")[0]
        if total <= 1:
            return cls(engine, total, None)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        folder = sections[0].reach.run.job.layout.logs_dir / "partial"
        path = folder / f"{engine}-{stamp}"
        _tell(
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
        """Tell that candidate *index* ended and keep what it made; how many
        candidates have ended."""
        if self.path is not None:
            Proposals(() if made is None else (made,), () if failed is None else (failed,)).save(
                self.path / f"{index:05d}.pkl"
            )
        with self.lock:
            self.done += 1
            done = self.done
        if self.path is not None:
            _tell(f"[{self.engine}] {done}/{self.total} {section} {outcome} in {seconds:.1f} s")
        return done


def _tell(line: str) -> None:
    """Write *line* to standard error at once, so a log shows it as it happens."""
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def mask_for(value: Any, section: Section) -> Any:
    """The section mask a fit of *section* takes: *value* as it is, or its
    entry for the section when it is a dict (None when the dict has none)."""
    return for_section(value, section)


def for_section(value: Any, section: Section) -> Any:
    """*value*, or its entry for *section* when it is a dict of section ids
    (each section's own mask); a section without one gets none."""
    if isinstance(value, dict):
        return value.get(section.id)
    return value


def start_params(start: Any, section: Section) -> list[float] | None:
    """*start* (None, a transform :class:`~langslice.library.proposal.Proposal`
    of *section*, or a 2x3 / 3x3 map from fit-grid pixels to native atlas
    pixels, ``Section.transform_from``'s form; a dict of them by section id)
    as the six numbers an affine fit starts from; None for the section's own
    transform."""
    from langslice.library.proposal import Proposal

    held = for_section(start, section)
    if held is None:
        return None
    if not isinstance(held, Proposal):
        held = section.transform_from(held)
    if held.id != section.id:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"the start is {held.id}'s proposal, not {section.id}'s"
        )
    transform = held.stored.transform
    if transform is None:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "the start proposal holds no transform")
    return [float(value) for value in transform.params]
